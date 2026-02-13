import os
import sys
import importlib
import argparse
import math
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler

from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # headless-safe; we save plots instead of showing
import matplotlib.pyplot as plt

# ---- fastMRI / helpers (as in your original code) ----
import fastmri
from fastmri.data.subsample import EquiSpacedMaskFunc
from fastmri.data.transforms import apply_mask

# NOTE: keep this flag if you still reload modules when in notebook
is_notebook = False


def reload_modules():
    if is_notebook:
        import helper.load_mri_data  # noqa: F401
        importlib.reload(sys.modules['helper.load_mri_data'])
        from helper.load_mri_data import (
            show_coils, show_multicoil_K_I, convert_K_to_I, convert_I_to_K,
            rss_combine, Custom_FastMRIDataset, Custom_FMRI_DataLoader_nil,
        )
        print("Reloaded Modules")

# strict import (non-notebook)
from helper.load_mri_data import (
    show_coils, show_multicoil_K_I, convert_K_to_I, convert_I_to_K,
    rss_combine, Custom_FastMRIDataset, Custom_FMRI_DataLoader_nil,
)
import helper.activation_functions as actf
import helper.loss_functions as lssf
import helper.layer_functions as layf


# -------------------- DDP utilities --------------------

def ddp_init(backend: str = "nccl") -> int:
    """Initialize DDP if launched with torchrun; set device; return local_rank."""
    if os.environ.get("RANK") is None:
        # Not a torchrun launch; single process
        return -1
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend, init_method="env://")
    return local_rank

def is_dist():
    return dist.is_available() and dist.is_initialized()

def get_rank():
    return dist.get_rank() if is_dist() else 0

def is_main():
    return get_rank() == 0

def barrier():
    if is_dist():
        dist.barrier()

def cleanup():
    if is_dist():
        dist.destroy_process_group()

def seed_all(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# -------------------- Model --------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, base_ch=64):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)
        self.middle = ConvBlock(base_ch * 4, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.final = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        m = self.middle(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(m), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.final(d1)


# -------------------- Complex helpers --------------------

def complex_to_chan(x: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(x):
        return torch.cat([x.real, x.imag], dim=1)
    elif x.shape[-1] == 2:
        real = x[..., 0]
        imag = x[..., 1]
        return torch.cat([real, imag], dim=1)
    else:
        return x

def complex_mse_loss(output, target):
    real_loss = F.mse_loss(output[..., 0], target[..., 0])
    imag_loss = F.mse_loss(output[..., 1], target[..., 1])
    return real_loss + imag_loss

# -------------------- Train / Val loops --------------------

def make_dataloaders(data_path: str,
                     batch_size: int,
                     num_workers: int,
                     input_req,
                     output_req,
                     mask_center_frac=0.1,
                     accel=2):
    dataset = Custom_FMRI_DataLoader_nil(
        data_path,
        mask_func=EquiSpacedMaskFunc(center_fractions=[mask_center_frac], accelerations=[accel]),
        input_req=list(input_req),
        output_req=list(output_req),
    )

    dataset_size = len(dataset)
    train_size = int(0.7 * dataset_size)
    val_size = dataset_size - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    if is_dist():
        train_sampler = DistributedSampler(train_ds, shuffle=True)
        val_sampler = DistributedSampler(val_ds, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader, train_sampler, val_sampler, dataset

def train_one_epoch(model, loader, optimizer, scaler, criterion, device, epoch, train_sampler=None):
    model.train()
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)

    running = 0.0
    iterator = loader if not is_main() else tqdm(loader, desc=f"Train {epoch}")

    for sample in iterator:
        inputs_np = sample['masked_k_space']
        targets_np = sample['full_k_space']

        inputs = torch.from_numpy(inputs_np) if isinstance(inputs_np, np.ndarray) else inputs_np
        targets = torch.from_numpy(targets_np) if isinstance(targets_np, np.ndarray) else targets_np

        inputs = complex_to_chan(inputs).to(device, non_blocking=True)
        targets = complex_to_chan(targets).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type='cuda' if device.type == 'cuda' else 'cpu', dtype=torch.float16 if device.type == 'cuda' else torch.bfloat16):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        running += float(loss.item())

    return running / max(1, len(loader))

def validate(model, loader, criterion, device):
    model.eval()
    running = 0.0
    iterator = loader if not is_main() else tqdm(loader, desc="Valid")
    with torch.no_grad():
        for sample in iterator:
            inputs_np = sample['masked_k_space']
            targets_np = sample['full_k_space']

            inputs = torch.from_numpy(inputs_np) if isinstance(inputs_np, np.ndarray) else inputs_np
            targets = torch.from_numpy(targets_np) if isinstance(targets_np, np.ndarray) else targets_np

            inputs = complex_to_chan(inputs).to(device, non_blocking=True)
            targets = complex_to_chan(targets).to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running += float(loss.item())

    return running / max(1, len(loader))

# -------------------- Main --------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='/home/mahesh/health_ai_ons/data_ons/filtered_data/coil4_size640_320_new.npy')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--base-ch', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--out-dir', type=str, default='./runs/exp1')
    parser.add_argument('--backend', type=str, default='nccl')
    # fastMRI mask defaults
    parser.add_argument('--center-frac', type=float, default=0.1)
    parser.add_argument('--accel', type=int, default=2)

    # your original req vectors
    parser.add_argument('--input-req', type=int, nargs=5, default=[1, 0, 0, 0, 0])
    parser.add_argument('--output-req', type=int, nargs=4, default=[1, 0, 0, 0])

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    local_rank = ddp_init(args.backend)

    # Device per process
    if local_rank >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    seed_all(args.seed + (get_rank()))

    # Build data
    train_loader, val_loader, train_sampler, val_sampler, full_dataset = make_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_req=args.input_req,
        output_req=args.output_req,
        mask_center_frac=args.center_frac,
        accel=args.accel,
    )

    # Infer coil/channel C from first sample
    sample0 = full_dataset[0]
    C = sample0['full_k_space'].shape[0]
    in_ch = 2 * C
    out_ch = 2 * C

    model = UNet(in_channels=in_ch, out_channels=out_ch, base_ch=args.base_ch).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = complex_mse_loss

    # AMP scaler
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == 'cuda'))

    # Wrap with DDP
    if is_dist():
        model = DDP(model, device_ids=[local_rank] if device.type == 'cuda' else None,
                    output_device=local_rank if device.type == 'cuda' else None,
                    find_unused_parameters=False)

    best_val = math.inf
    train_hist = []
    val_hist = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device, epoch, train_sampler)
        val_loss = validate(model, val_loader, criterion, device)

        # Gather best on rank 0 only
        if is_main():
            train_hist.append(train_loss)
            val_hist.append(val_loss)
            print(f"Epoch {epoch:03d}: train {train_loss:.6f} | val {val_loss:.6f}")

            # checkpoint
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
            ckpt = {
                'epoch': epoch,
                'model_state': model.module.state_dict() if isinstance(model, DDP) else model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_val': best_val,
                'args': vars(args),
            }
            torch.save(ckpt, os.path.join(args.out_dir, 'last.pt'))
            if is_best:
                torch.save(ckpt, os.path.join(args.out_dir, 'best.pt'))

    # Plot (rank 0 only)
    if is_main():
        plt.figure(figsize=(8, 5))
        xs = list(range(1, len(train_hist) + 1))
        plt.plot(xs, train_hist, label='Train')
        plt.plot(xs, val_hist, label='Val')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        fig_path = os.path.join(args.out_dir, 'loss_curve.png')
        plt.savefig(fig_path, bbox_inches='tight')
        print(f"Saved plot to {fig_path}")

    cleanup()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        if is_main():
            print("Interrupted – cleaning up…")
        cleanup()
