import torch
import torch.nn as nn
import torch.nn.functional as F
from . import activation_functions as actf

# Apply complex conv given real and imag conv layers, this is going to be very important functionality
def apply_complex(x, conv_real, conv_imag):
    xr, xi = x[..., 0], x[..., 1]  # real, imag
    yr = conv_real(xr) - conv_imag(xi)
    yi = conv_real(xi) + conv_imag(xr)
    return torch.stack([yr, yi], dim=-1)  # [B, Cout, H_out, W_out, 2]


## DD
class ComplexConv2dV2(nn.Module): ## Base Convolution Function
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 output_padding=0,
                 groups=1,
                 bias=True,
                 dilation=1,
                 padding_mode='zeros'):
        super().__init__()
        self.conv_r = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, output_padding=output_padding,
                                groups=groups, bias=bias, dilation=dilation, padding_mode=padding_mode)
        self.conv_i = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, output_padding=output_padding,
                                groups=groups, bias=bias, dilation=dilation, padding_mode=padding_mode)

    def forward(self, x):
        # x: [B, C, H, W, 2]
        xr, xi = x[..., 0], x[..., 1]  # real, imag
        yr = self.conv_r(xr) - self.conv_i(xi)
        yi = self.conv_r(xi) + self.conv_i(xr)
        return torch.stack([yr, yi], dim=-1)  # [B, Cout, H_out, W_out, 2]

## DD
class ComplexConvTranspose2dV2(nn.Module):## Transposed Conv For Upsampling
    def __init__(self, in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 output_padding=0,
                 groups=1,
                 bias=True,
                 dilation=1,
                 padding_mode='zeros'): # , CR_mode=False
        super().__init__()
        self.deconv_r = nn.ConvTranspose2d(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, output_padding=output_padding,
                                           groups=groups, bias=bias, dilation=dilation, padding_mode=padding_mode)
        self.deconv_i = nn.ConvTranspose2d(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, output_padding=output_padding,
                                           groups=groups, bias=bias, dilation=dilation, padding_mode=padding_mode)

    def forward(self, x):
        # x: [B, C, H, W, 2]
        xr, xi = x[..., 0], x[..., 1]
        yr = self.deconv_r(xr) - self.deconv_i(xi)
        yi = self.deconv_r(xi) + self.deconv_i(xr)
        return torch.stack([yr, yi], dim=-1)  # [B, Cout, H_up, W_up, 2]


class ComplexConvBlock(nn.Module):## Double Convolution
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, act=actf.SplitReLU()):
        super().__init__()
        self.conv1 = ComplexConv2dV2(in_ch, out_ch, kernel_size=kernel_size, padding=padding)
        self.conv2 = ComplexConv2dV2(out_ch, out_ch, kernel_size=kernel_size, padding=padding)
        self.act = act

    def forward(self, x):
        x = self.conv1(x)
        # xr, xi = x[..., 0], x[..., 1]
        # x = torch.stack([self.act(xr), self.act(xi)], dim=-1)
        x = self.act(x)

        x = self.conv2(x)
        # xr, xi = x[..., 0], x[..., 1]
        # x = torch.stack([self.act(xr), self.act(xi)], dim=-1)
        x = self.act(x)
        return x

## DD
class ComplexDownBlock(nn.Module): ## DownSample Block
    ## Outpus both extra block to be added on and downsampled block
    def __init__(self, in_ch, out_ch, 
                 kernel_size=3,
                 stride=2,
                 padding=1,
                 output_padding=0,
                 groups=1,
                 bias=True,
                 dilation=1,
                 padding_mode='zeros'):
        super().__init__()
        self.block = ComplexConvBlock(in_ch, out_ch) 
        # down: keep channel count out_ch but reduce spatial dims by 2
        self.down = ComplexConv2dV2(out_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = self.block(x)      
        x_down = self.down(x) 
        return x, x_down

## DD
class ComplexUpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch,
                 kernel_size=2,
                 stride=2,
                 padding=0,
                 output_padding=0,
                 groups=1,
                 bias=True,
                 dilation=1,
                 padding_mode='zeros'):
        super().__init__()
        # up: produce out_ch channels after upsampling
        self.up = ComplexConvTranspose2dV2(in_ch, out_ch, kernel_size=kernel_size, stride=stride)
        # after concat channels = out_ch + skip_ch
        self.fuse = ComplexConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)  # upsampled: [B, out_ch, H*2, W*2, 2]

        # center-crop skip to match x if required
        H, W = x.shape[2], x.shape[3]
        Hs, Ws = skip.shape[2], skip.shape[3]
        if (Hs != H) or (Ws != W):
            dh = max((Hs - H) // 2, 0)
            dw = max((Ws - W) // 2, 0)
            skip = skip[:, :, dh:dh + H, dw:dw + W, :]

        x = torch.cat([x, skip], dim=1)  # concat along channel axis
        x = self.fuse(x)
        return x


# class ComplexConv2dV2(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
#         super().__init__()
#         self.conv_r = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)
#         self.conv_i = nn.Conv2d(in_channels, out_channels, kernel_size, **kwargs)

#     def forward(self, input):
#         # input: [B, C_in, H, W, 2]
#         real = input[..., 0]
#         imag = input[..., 1]
#         out_real = self.conv_r(real) - self.conv_i(imag)
#         out_imag = self.conv_r(imag) + self.conv_i(real)

#         return torch.stack([out_real, out_imag], dim=-1)  # [B, C_out, H_out, W_out, 2]


class ComplexBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if affine:
            self.weight = nn.Parameter(torch.ones(num_features, 2, 2))  # 2x2 matrix per channel
            self.bias = nn.Parameter(torch.zeros(num_features, 2))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

        self.register_buffer('running_mean', torch.zeros(num_features, 2))
        self.register_buffer('running_covar', torch.eye(2).repeat(num_features, 1, 1))

    def forward(self, x):
        # x: [B, C, H, W, 2]
        xr, xi = x[...,0], x[...,1]
        B, C, H, W = xr.shape

        # Flatten spatial
        xr = xr.contiguous().view(B, C, -1)
        xi = xi.contiguous().view(B, C, -1)

        # Means
        mean_r = xr.mean(-1)
        mean_i = xi.mean(-1)
        mean = torch.stack([mean_r, mean_i], dim=-1)  # [B, C, 2]

        # Center
        xr_c = xr - mean_r.unsqueeze(-1)
        xi_c = xi - mean_i.unsqueeze(-1)

        # Covariance [C, 2, 2]
        cov_rr = (xr_c * xr_c).mean(-1) + self.eps
        cov_ii = (xi_c * xi_c).mean(-1) + self.eps
        cov_ri = (xr_c * xi_c).mean(-1)

        cov = torch.stack([
            torch.stack([cov_rr, cov_ri], dim=-1),
            torch.stack([cov_ri, cov_ii], dim=-1)
        ], dim=-2)  # [B, C, 2, 2]

        # Normalize (whitening)
        x_out = []
        for b in range(B):
            xr_b, xi_b = xr_c[b], xi_c[b]  # [C, N]
            vec = torch.stack([xr_b, xi_b], dim=-1)  # [C, N, 2]

            cov_b = cov[b]  # [C, 2, 2]
            inv_std = torch.inverse(torch.cholesky(cov_b))  # [C, 2, 2]

            normed = torch.einsum("cni, cij -> cnj", vec, inv_std)  # [C, N, 2]

            if self.affine:
                normed = torch.einsum("cnj, cij -> cni", normed, self.weight) + self.bias

            x_out.append(normed)

        x_out = torch.stack(x_out, dim=0)  # [B, C, N, 2]
        x_out = x_out.permute(0,1,3,2).contiguous().view(B, C, 2, H, W)
        xr, xi = x_out[:,:,0], x_out[:,:,1]
        return torch.stack([xr, xi], dim=-1)  # [B, C, H, W, 2]


# # Normalization Layers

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


import torch
import torch.nn as nn
import torch.nn.functional as F

# class ComplexMaxPool2dMask_NoUnfold(nn.Module):
#     def __init__(self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
#         super().__init__()
#         self.kernel_size = kernel_size
#         self.stride = stride
#         self.padding = padding
#         self.dilation = dilation
#         self.ceil_mode = ceil_mode

#     def forward(self, input):
#         # input: [B, C, H, W, 2]
#         real = input[..., 0]  # [B, C, H, W]
#         imag = input[..., 1]  # [B, C, H, W]

#         # Compute magnitude
#         magnitude = torch.sqrt(real**2 + imag**2)

#         # Get max magnitude and indices
#         max_vals, max_indices = F.max_pool2d(
#             magnitude,
#             kernel_size=self.kernel_size,
#             stride=self.stride,
#             padding=self.padding,
#             dilation=self.dilation,
#             return_indices=True,
#             ceil_mode=self.ceil_mode
#         )

#         # Create a zero mask same size as magnitude
#         mask = torch.zeros_like(magnitude, dtype=torch.bool)

#         # Fill mask with True at max locations
#         mask = mask.flatten(start_dim=2)
#         # max_indices is [B, C, H_out, W_out] -> flatten to match mask
#         mask.scatter_(2, max_indices.flatten(start_dim=2), True)
#         mask = mask.view_as(magnitude)  # reshape back to [B, C, H, W]

#         # Apply mask to real and imag
#         real_masked = real * mask
#         imag_masked = imag * mask

#         # Pool using same max indices (sum works because only 1 value is kept per window)
#         real_pooled = F.max_pool2d(real_masked, kernel_size=self.kernel_size,
#                                    stride=self.stride, padding=self.padding,
#                                    dilation=self.dilation, ceil_mode=self.ceil_mode)
#         imag_pooled = F.max_pool2d(imag_masked, kernel_size=self.kernel_size,
#                                    stride=self.stride, padding=self.padding,
#                                    dilation=self.dilation, ceil_mode=self.ceil_mode)

#         return torch.stack([real_pooled, imag_pooled], dim=-1), mask

## Complex Max Pooling
class ComplexMaxPool2dV2(nn.Module):
    def __init__(self, kernel_size, **kwargs):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size, **kwargs)

    def forward(self, input):
        real, imag = input.chunk(2, dim=1)
        return torch.cat([self.pool(real), self.pool(imag)], dim=1)


# # class ComplexLinearV2(nn.Module):
# #     def __init__(self, in_features, out_features, bias=True):
# #         super().__init__()
# #         self.linear_r = nn.Linear(in_features, out_features, bias=bias)
# #         self.linear_i = nn.Linear(in_features, out_features, bias=bias)

# #     def forward(self, input):
# #         # input shape: [batch, 2*in_features]
# #         real, imag = input.chunk(2, dim=1)
# #         out_real = self.linear_r(real) - self.linear_i(imag)
# #         out_imag = self.linear_r(imag) + self.linear_i(real)
# #         return torch.cat([out_real, out_imag], dim=1)

# class ComplexLinearV2(nn.Module):
#     def __init__(self, in_features, out_features, bias=True):
#         super().__init__()
#         self.linear_r = nn.Linear(in_features, out_features, bias=bias)
#         self.linear_i = nn.Linear(in_features, out_features, bias=bias)

#     def forward(self, input):
#         # input: [B, features, 2]
#         real = input[..., 0]
#         imag = input[..., 1]
#         out_real = self.linear_r(real) - self.linear_i(imag)
#         out_imag = self.linear_r(imag) + self.linear_i(real)
#         return torch.stack([out_real, out_imag], dim=-1)

# # class ComplexDropoutV2(nn.Module):
# #     def __init__(self, p=0.5):
# #         super().__init__()
# #         self.dropout = nn.Dropout(p)

# #     def forward(self, input):
# #         real, imag = input.chunk(2, dim=1)
# #         return torch.cat([self.dropout(real), self.dropout(imag)], dim=1)


# # class ComplexLayerNormV2(nn.Module):
# #     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
# #         super().__init__()
# #         self.ln_r = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
# #         self.ln_i = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

# #     def forward(self, input):
# #         real, imag = input.chunk(2, dim=-1)  # assuming last dim is features
# #         out_real = self.ln_r(real)
# #         out_imag = self.ln_i(imag)
# #         return torch.cat([out_real, out_imag], dim=-1)

# # class ComplexLayerNormV2(nn.Module):
# #     def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
# #         super().__init__()
# #         self.ln_r = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
# #         self.ln_i = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

# #     def forward(self, input):
# #         # input: [..., 2]
# #         real = input[..., 0]
# #         imag = input[..., 1]
# #         out_real = self.ln_r(real)
# #         out_imag = self.ln_i(imag)
# #         return torch.stack([out_real, out_imag], dim=-1)

    
# class ComplexDropoutV2(nn.Module):
#     def __init__(self, p=0.5):
#         super().__init__()
#         self.dropout = nn.Dropout(p)

#     def forward(self, input):
#         real = input[..., 0]
#         imag = input[..., 1]
#         out_real = self.dropout(real)
#         out_imag = self.dropout(imag)
#         return torch.stack([out_real, out_imag], dim=-1)


# # Complex Linear Layer
# class ComplexLinearV2(nn.Module):
#     def __init__(self, in_features, out_features):
#         super().__init__()
#         self.real = nn.Linear(in_features, out_features)
#         self.imag = nn.Linear(in_features, out_features)

#     def forward(self, x):
#         # x: [batch, features, 2]
#         x_r, x_i = x[..., 0], x[..., 1]
#         r = self.real(x_r) - self.imag(x_i)
#         i = self.real(x_i) + self.imag(x_r)
#         return torch.stack([r, i], dim=-1)  # [batch, features, 2]

# # Complex Down Block using Linear
# class ComplexDownBlock(nn.Module):
#     def __init__(self, in_features, out_features):
#         super().__init__()
#         self.fc = ComplexLinearV2(in_features, out_features)
#         self.act = actf.SplitReLU()

#     def forward(self, x):
#         x = self.fc(x)
#         x = self.act(x)
#         return x



# # Complex Up Block with Skip Connection
# class ComplexUpBlock(nn.Module):
#     def __init__(self, in_features, out_features):
#         super().__init__()
#         self.fc = ComplexLinearV2(in_features, out_features)
#         self.act = actf.SplitReLU()
#     def forward(self, x, skip):
#         # x, skip: [batch, features, 2]
#         # 1. Separate real and imaginary parts
#         x_r, x_i = x[..., 0], x[..., 1]
#         s_r, s_i = skip[..., 0], skip[..., 1]

#         # 2. Concatenate real with real, imag with imag
#         out_r = torch.cat([x_r, s_r], dim=1)
#         out_i = torch.cat([x_i, s_i], dim=1)

#         # 3. Stack back to complex format
#         x = torch.stack([out_r, out_i], dim=-1)  # [B, features_concat, 2]

#         # 4. Apply complex linear and activation
#         x = self.fc(x)
#         x = self.act(x)
#         return x