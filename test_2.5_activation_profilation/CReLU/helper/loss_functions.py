import torch
import torch.nn.functional as F

def complex_mse_loss_modulated(pred, target):
    """
    Complex MSE loss on stacked format.
    pred, target: tensors with shape [..., 2] (last dim: real=0, imag=1)
    """
    real_loss = F.mse_loss(pred[..., 0], target[..., 0])
    imag_loss = F.mse_loss(pred[..., 1], target[..., 1])
    return real_loss + imag_loss


def magnitude_mse_loss_modulated(pred, target):
    """
    Magnitude MSE loss on complex numbers in stacked format.
    """
    pred_mag = torch.sqrt(pred[..., 0]**2 + pred[..., 1]**2 + 1e-12)
    target_mag = torch.sqrt(target[..., 0]**2 + target[..., 1]**2 + 1e-12)
    return F.mse_loss(pred_mag, target_mag)


def phase_loss_modulated(pred, target):
    """
    Phase difference loss.
    Computes angle difference wrapped to [-pi, pi].
    """
    pred_angle = torch.atan2(pred[..., 1], pred[..., 0])
    target_angle = torch.atan2(target[..., 1], target[..., 0])
    diff = pred_angle - target_angle
    # Wrap phase difference between [-pi, pi]
    diff = (diff + torch.pi) % (2 * torch.pi) - torch.pi
    return torch.mean(diff ** 2)


def hybrid_complex_loss_modulated(pred, target, alpha=0.5):
    """
    Weighted sum of magnitude and phase losses.
    alpha: weight for magnitude loss, (1-alpha) for phase loss.
    """
    mag_loss = magnitude_mse_loss_modulated(pred, target)
    ph_loss = phase_loss_modulated(pred, target)
    return alpha * mag_loss + (1 - alpha) * ph_loss


def complex_mae_loss_modulated(pred, target):
    real_loss = torch.mean(torch.abs(pred[..., 0] - target[..., 0]))
    imag_loss = torch.mean(torch.abs(pred[..., 1] - target[..., 1]))
    return real_loss + imag_loss


def complex_cosine_similarity_loss(pred, target):
    pred_vec = pred.view(-1, 2)
    target_vec = target.view(-1, 2)
    cos_sim = F.cosine_similarity(pred_vec, target_vec, dim=1)
    # loss = 1 - mean cosine similarity (max similarity = 1)
    return 1 - torch.mean(cos_sim)
