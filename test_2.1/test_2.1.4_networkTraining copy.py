
import numpy as np
import sys
import importlib
import fastmri
from numpy import random
import matplotlib.pyplot as plt
from fastmri.data.subsample import EquiSpacedMaskFunc
from fastmri.data.transforms import apply_mask
from torch.utils.data import DataLoader, random_split
from torch import optim
from tqdm import tqdm
import logging
import os
import torch 
import torch.nn as nn
import torch.nn.functional as F
from helper.load_mri_data import show_coils, show_multicoil_K_I, convert_K_to_I, convert_I_to_K, rss_combine, Custom_FastMRIDataset, Custom_FMRI_DataLoader_nil
import helper.activation_functions as actf
import helper.loss_functions as lssf
import helper.layer_functions as layf


is_notebook = True
def reload_modules(): 
    if is_notebook:
        importlib.reload(sys.modules['helper.load_mri_data'])  # Reloading the file to reflect changes
        from helper.load_mri_data import show_coils, show_multicoil_K_I, convert_K_to_I, convert_I_to_K, rss_combine, Custom_FastMRIDataset, Custom_FMRI_DataLoader_nil
        print("Reloaded Modules")
reload_modules()


def complex_modulateV2(real_part, imag_part):
    real_part_extend = torch.unsqueeze(real_part, -1)
    imag_part_extend = torch.unsqueeze(imag_part, -1)
    input_modulate = torch.cat([real_part_extend, imag_part_extend], -1) 
    return input_modulate

def complex_demodulateV2(input):
    real_part = input[...,0]
    imag_part = input[...,1]
    return real_part, imag_part

def apply_complexV2(fr, fi, input):
    """Multiplication like operation"""
    real_part, imag_part = complex_demodulateV2(input)
    op_real = (fr(real_part) - fi(imag_part))
    op_imag = (fr(imag_part) + fi(real_part))
    op = complex_modulateV2(op_real, op_imag)
    return op

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, base_ch=64):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch*2)
        self.enc3 = ConvBlock(base_ch*2, base_ch*4)

        self.pool = nn.MaxPool2d(2)

        self.middle = ConvBlock(base_ch*4, base_ch*8)

        self.up3 = nn.ConvTranspose2d(base_ch*8, base_ch*4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch*8, base_ch*4)

        self.up2 = nn.ConvTranspose2d(base_ch*4, base_ch*2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch*4, base_ch*2)

        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch*2, base_ch)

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


# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_size = 50000
batch_size = 4
num_epochs = 20
input_req=[1, 0, 0, 0, 0]
output_req=[1, 0, 0, 0]
dataset_check = 1


# dataset = create_synthetic_dataset(num_samples=500, input_size=input_size)
data_path = '/home/mahesh/health_ai_ons/data_ons/filtered_data/coil4_size640_320_new.npy'
dataset = Custom_FMRI_DataLoader_nil(
            data_path,
            mask_func=EquiSpacedMaskFunc(center_fractions=[0.1], accelerations=[2]),
            input_req=list(input_req),
            output_req=list(output_req)
        )
# Custom_FastMRIDataset(data_path)

print(dataset.length)

dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)


def chan_to_complex(x: torch.Tensor) -> torch.Tensor:
    B, C2, H, W = x.shape
    C = C2 // 2
    real = x[:, :C]
    imag = x[:, C:]
    return torch.complex(real, imag)

def complex_to_chan(x: torch.Tensor) -> torch.Tensor:
    # If x is complex dtype tensor, split real and imag channels
    if torch.is_complex(x):
        return torch.cat([x.real, x.imag], dim=1)

    # If x is real dtype but last dim = 2 for real/imag, reshape accordingly
    elif x.shape[-1] == 2:
        real = x[..., 0]
        imag = x[..., 1]
        # move last dim (real/imag) into channel dim (assumed channel is dim=1)
        return torch.cat([real, imag], dim=1)

    else:
        # assume x already has 2*C channels (real and imag separated)
        return x


def complex_mse_loss(output, target):
    real_loss = nn.functional.mse_loss(output[..., 0], target[..., 0])
    imag_loss = nn.functional.mse_loss(output[..., 1], target[..., 1])
    return real_loss + imag_loss


C = dataset[0]['full_k_space'].shape[0]  # Get coil/channel dimension
model = UNet(in_channels=2*C, out_channels=2*C).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion=complex_mse_loss


from torch.utils.data import DataLoader, random_split

dataset_size = len(dataset)  # Total number of samples, e.g. 1990
train_size = int(0.7 * dataset_size)
val_size = dataset_size - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)


losses = []
val_losses = []  # To store validation losses

for epoch in range(num_epochs):
    # Training
    model.train()
    total_loss = 0
    pbar_train = tqdm(train_dataloader, desc=f"Training Epoch {epoch+1}/{num_epochs}")
    for sample in pbar_train:
        inputs_np = sample['masked_k_space']
        targets_np = sample['full_k_space']

        if isinstance(inputs_np, np.ndarray):
            inputs = torch.from_numpy(inputs_np)
        else:
            inputs = inputs_np

        if isinstance(targets_np, np.ndarray):
            targets = torch.from_numpy(targets_np)
        else:
            targets = targets_np

        inputs = inputs.to(device)
        targets = targets.to(device)

        inputs = complex_to_chan(inputs)
        targets = complex_to_chan(targets)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar_train.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{num_epochs} - Training Loss: {avg_loss}")

    # Validation
    model.eval()
    val_loss_total = 0
    with torch.no_grad():
        pbar_val = tqdm(val_dataloader, desc=f"Validation Epoch {epoch+1}/{num_epochs}")
        for sample in pbar_val:
            inputs_np = sample['masked_k_space']
            targets_np = sample['full_k_space']

            if isinstance(inputs_np, np.ndarray):
                inputs = torch.from_numpy(inputs_np)
            else:
                inputs = inputs_np

            if isinstance(targets_np, np.ndarray):
                targets = torch.from_numpy(targets_np)
            else:
                targets = targets_np

            inputs = inputs.to(device)
            targets = targets.to(device)

            inputs = complex_to_chan(inputs)
            targets = complex_to_chan(targets)

            outputs = model(inputs)
            val_loss = criterion(outputs, targets)
            val_loss_total += val_loss.item()
            pbar_val.set_postfix(val_loss=val_loss.item())

    avg_val_loss = val_loss_total / len(dataloader)
    val_losses.append(avg_val_loss)
    print(f"Epoch {epoch+1}/{num_epochs} - Validation Loss: {avg_val_loss}")


import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.plot(range(1, num_epochs+1), losses, label='Training Loss', marker='o')
plt.plot(range(1, num_epochs+1), val_losses, label='Validation Loss', marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss per Epoch')
plt.legend()
plt.grid(True)
plt.show()

