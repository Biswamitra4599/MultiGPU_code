import torch
import torch.nn as nn
import torch.nn.functional as F

# Complex Representation of the basics
class SplitReLU(nn.Module):
    def forward(self, x):
        return torch.stack([F.relu(x[..., 0], inplace=False), F.relu(x[..., 1], inplace=False)], dim=-1)

class SplitLeakyReLU(nn.Module):
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.slope = negative_slope

    def forward(self, x):
        return torch.stack([
            F.leaky_relu(x[..., 0], self.slope),
            F.leaky_relu(x[..., 1], self.slope)
        ], dim=-1)

class SplitSigmoid(nn.Module):
    def forward(self, x):
        return torch.stack([torch.sigmoid(x[..., 0]), torch.sigmoid(x[..., 1])], dim=-1)

class SplitTanh(nn.Module):
    def forward(self, x):
        return torch.stack([torch.tanh(x[..., 0]), torch.tanh(x[..., 1])], dim=-1)

class ModReLU(nn.Module):
    def __init__(self, bias=0.0):
        super().__init__()
        self.bias = bias

    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        modulus = torch.sqrt(real**2 + imag**2 + 1e-6)
        scale = F.relu(modulus + self.bias) / (modulus + 1e-6)
        return torch.stack([real * scale, imag * scale], dim=-1)

class ZReLU(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        mask = (real > 0) & (imag > 0)
        return x * mask.unsqueeze(-1)

class Cardioid(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        phase = torch.atan2(imag, real)
        scale = 0.5 * (1 + torch.cos(phase))
        return torch.stack([real * scale, imag * scale], dim=-1)

class ComplexTanh(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        z = torch.complex(real, imag)
        tanh_z = torch.tanh(z)
        return torch.stack([tanh_z.real, tanh_z.imag], dim=-1)

class ComplexSigmoid(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        z = torch.complex(real, imag)
        sig_z = 1 / (1 + torch.exp(-z))
        return torch.stack([sig_z.real, sig_z.imag], dim=-1)

class PhaseReLU(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        phase = torch.atan2(imag, real)
        mask = (phase > 0)
        return x * mask.unsqueeze(-1)

class SoftPhase(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        phase = torch.atan2(imag, real)
        scale = torch.sigmoid(phase)
        return torch.stack([real * scale, imag * scale], dim=-1)

class ComplexSwish(nn.Module):
    def forward(self, x):
        real, imag = x[..., 0], x[..., 1]
        z = torch.complex(real, imag)
        swish_z = z * torch.sigmoid(z)
        return torch.stack([swish_z.real, swish_z.imag], dim=-1)

class CReLU(nn.Module):
    def forward(self, x):
        real, imag = F.relu(x[..., 0]), F.relu(x[..., 1])
        return torch.cat([real, imag], dim=-1).unsqueeze(-1)  # May need reshaping
