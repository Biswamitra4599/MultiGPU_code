import torch
import torch.nn as nn
import torch.nn.functional as F
from . import activation_functions as actf

# #Complex Convolution 2D
# class ComplexConv2dV2(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
#         super().__init__()
#         self.conv_r = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)
#         self.conv_i = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)

#     def forward(self, input):
#         # input shape: [batch, 2*in_channels, H, W]
#         real, imag = input.chunk(2, dim=1)  # split real and imag parts
#         out_real = self.conv_r(real) - self.conv_i(imag)
#         out_imag = self.conv_r(imag) + self.conv_i(real)
#         return torch.cat([out_real, out_imag], dim=1)  # concatenate real & imag
class ComplexConv2dV2(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
        super().__init__()
        self.conv_r = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)
        self.conv_i = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)

    def forward(self, input):
        # input: [B, C_in, H, W, 2]
        real = input[..., 0]
        imag = input[..., 1]

        out_real = self.conv_r(real) - self.conv_i(imag)
        out_imag = self.conv_r(imag) + self.conv_i(real)

        return torch.stack([out_real, out_imag], dim=-1)  # [B, C_out, H_out, W_out, 2]



# # Normalization Layers
# ## Complex batch Normalization
# class ComplexBatchNormV2(nn.Module):
#     def __init__(self, num_features):
#         super().__init__()
#         self.bn_r = nn.BatchNorm2d(num_features)
#         self.bn_i = nn.BatchNorm2d(num_features)

#     def forward(self, input):
#         real, imag = input.chunk(2, dim=1)
#         return torch.cat([self.bn_r(real), self.bn_i(imag)], dim=1)

class ComplexBatchNormV2(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.bn_r = nn.BatchNorm2d(num_features)
        self.bn_i = nn.BatchNorm2d(num_features)

    def forward(self, input):
        # input: [B, C, H, W, 2]
        real = input[..., 0]
        imag = input[..., 1]
        out_real = self.bn_r(real)
        out_imag = self.bn_i(imag)
        return torch.stack([out_real, out_imag], dim=-1)


# # Pooling Layers
# ## Complex Average Pooling
# class ComplexAvgPool2dV2(nn.Module):
#     def __init__(self, kernel_size, **kwargs):
#         super().__init__()
#         self.pool = nn.AvgPool2d(kernel_size, **kwargs)

#     def forward(self, input):
#         real, imag = input.chunk(2, dim=1)
#         return torch.cat([self.pool(real), self.pool(imag)], dim=1)
class ComplexAvgPool2dV2(nn.Module):
    def __init__(self, kernel_size, **kwargs):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size, **kwargs)

    def forward(self, input):
        # input: [B, C, H, W, 2]
        real = input[..., 0]
        imag = input[..., 1]
        out_real = self.pool(real)
        out_imag = self.pool(imag)
        return torch.stack([out_real, out_imag], dim=-1)

# ## Complex Max Pooling
# class ComplexMaxPool2dV2(nn.Module):
#     def __init__(self, kernel_size, **kwargs):
#         super().__init__()
#         self.pool = nn.MaxPool2d(kernel_size, **kwargs)

#     def forward(self, input):
#         real, imag = input.chunk(2, dim=1)
#         return torch.cat([self.pool(real), self.pool(imag)], dim=1)


# class ComplexLinearV2(nn.Module):
#     def __init__(self, in_features, out_features, bias=True):
#         super().__init__()
#         self.linear_r = nn.Linear(in_features, out_features, bias=bias)
#         self.linear_i = nn.Linear(in_features, out_features, bias=bias)

#     def forward(self, input):
#         # input shape: [batch, 2*in_features]
#         real, imag = input.chunk(2, dim=1)
#         out_real = self.linear_r(real) - self.linear_i(imag)
#         out_imag = self.linear_r(imag) + self.linear_i(real)
#         return torch.cat([out_real, out_imag], dim=1)

class ComplexLinearV2(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear_r = nn.Linear(in_features, out_features, bias=bias)
        self.linear_i = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, input):
        # input: [B, features, 2]
        real = input[..., 0]
        imag = input[..., 1]
        out_real = self.linear_r(real) - self.linear_i(imag)
        out_imag = self.linear_r(imag) + self.linear_i(real)
        return torch.stack([out_real, out_imag], dim=-1)

# class ComplexDropoutV2(nn.Module):
#     def __init__(self, p=0.5):
#         super().__init__()
#         self.dropout = nn.Dropout(p)

#     def forward(self, input):
#         real, imag = input.chunk(2, dim=1)
#         return torch.cat([self.dropout(real), self.dropout(imag)], dim=1)


# class ComplexLayerNormV2(nn.Module):
#     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
#         super().__init__()
#         self.ln_r = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
#         self.ln_i = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

#     def forward(self, input):
#         real, imag = input.chunk(2, dim=-1)  # assuming last dim is features
#         out_real = self.ln_r(real)
#         out_imag = self.ln_i(imag)
#         return torch.cat([out_real, out_imag], dim=-1)

# class ComplexLayerNormV2(nn.Module):
#     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
#         super().__init__()
#         self.ln_r = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
#         self.ln_i = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

#     def forward(self, input):
#         # input: [..., 2]
#         real = input[..., 0]
#         imag = input[..., 1]
#         out_real = self.ln_r(real)
#         out_imag = self.ln_i(imag)
#         return torch.stack([out_real, out_imag], dim=-1)

    
class ComplexDropoutV2(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.dropout = nn.Dropout(p)

    def forward(self, input):
        real = input[..., 0]
        imag = input[..., 1]
        out_real = self.dropout(real)
        out_imag = self.dropout(imag)
        return torch.stack([out_real, out_imag], dim=-1)


# Complex Linear Layer
class ComplexLinearV2(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.real = nn.Linear(in_features, out_features)
        self.imag = nn.Linear(in_features, out_features)

    def forward(self, x):
        # x: [batch, features, 2]
        x_r, x_i = x[..., 0], x[..., 1]
        r = self.real(x_r) - self.imag(x_i)
        i = self.real(x_i) + self.imag(x_r)
        return torch.stack([r, i], dim=-1)  # [batch, features, 2]

# Complex Down Block using Linear
class ComplexDownBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = ComplexLinearV2(in_features, out_features)
        self.act = actf.SplitReLU()

    def forward(self, x):
        x = self.fc(x)
        x = self.act(x)
        return x



# Complex Up Block with Skip Connection
class ComplexUpBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = ComplexLinearV2(in_features, out_features)
        self.act = actf.SplitReLU()
    def forward(self, x, skip):
        # x, skip: [batch, features, 2]
        # 1. Separate real and imaginary parts
        x_r, x_i = x[..., 0], x[..., 1]
        s_r, s_i = skip[..., 0], skip[..., 1]

        # 2. Concatenate real with real, imag with imag
        out_r = torch.cat([x_r, s_r], dim=1)
        out_i = torch.cat([x_i, s_i], dim=1)

        # 3. Stack back to complex format
        x = torch.stack([out_r, out_i], dim=-1)  # [B, features_concat, 2]

        # 4. Apply complex linear and activation
        x = self.fc(x)
        x = self.act(x)
        return x