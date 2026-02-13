import torch
import torch.nn as nn
import torch.nn.functional as F
from . import activation_functions as actf


class ComplexConv2dV2(nn.Module): ## Base Convolution Function
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv_r = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.conv_i = nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)

    def forward(self, x):
        # x: [B, C, H, W, 2]
        xr, xi = x[..., 0], x[..., 1]  # real, imag
        yr = self.conv_r(xr) - self.conv_i(xi)
        yi = self.conv_r(xi) + self.conv_i(xr)
        return torch.stack([yr, yi], dim=-1)  # [B, Cout, H_out, W_out, 2]


class ComplexConvTranspose2dV2(nn.Module):## Transposed Conv For Upsampling
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0):
        super().__init__()
        self.deconv_r = nn.ConvTranspose2d(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, output_padding=output_padding)
        self.deconv_i = nn.ConvTranspose2d(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, output_padding=output_padding)

    def forward(self, x):
        # x: [B, C, H, W, 2]
        xr, xi = x[..., 0], x[..., 1]
        yr = self.deconv_r(xr) - self.deconv_i(xi)
        yi = self.deconv_r(xi) + self.deconv_i(xr)
        return torch.stack([yr, yi], dim=-1)  # [B, Cout, H_up, W_up, 2]


class ComplexConvBlock(nn.Module):## Double Convolution
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = ComplexConv2dV2(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = ComplexConv2dV2(out_ch, out_ch, kernel_size=3, padding=1)
        self.act = actf.SplitReLU()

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


class ComplexDownBlock(nn.Module): ## DownSample Block
    ## Outpus both extra block to be added on and downsampled block
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = ComplexConvBlock(in_ch, out_ch) 
        # down: keep channel count out_ch but reduce spatial dims by 2
        self.down = ComplexConv2dV2(out_ch, out_ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.block(x)      
        x_down = self.down(x) 
        return x, x_down


class ComplexUpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # up: produce out_ch channels after upsampling
        self.up = ComplexConvTranspose2dV2(in_ch, out_ch, kernel_size=2, stride=2)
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
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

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


# # # Normalization Layers
# # ## Complex batch Normalization
# # class ComplexBatchNormV2(nn.Module):
# #     def __init__(self, num_features):
# #         super().__init__()
# #         self.bn_r = nn.BatchNorm2d(num_features)
# #         self.bn_i = nn.BatchNorm2d(num_features)

# #     def forward(self, input):
# #         real, imag = input.chunk(2, dim=1)
# #         return torch.cat([self.bn_r(real), self.bn_i(imag)], dim=1)

# class ComplexBatchNormV2(nn.Module):
#     def __init__(self, num_features):
#         super().__init__()
#         self.bn_r = nn.BatchNorm2d(num_features)
#         self.bn_i = nn.BatchNorm2d(num_features)

#     def forward(self, input):
#         # input: [B, C, H, W, 2]
#         real = input[..., 0]
#         imag = input[..., 1]
#         out_real = self.bn_r(real)
#         out_imag = self.bn_i(imag)
#         return torch.stack([out_real, out_imag], dim=-1)


# # # Pooling Layers
# # ## Complex Average Pooling
# # class ComplexAvgPool2dV2(nn.Module):
# #     def __init__(self, kernel_size, **kwargs):
# #         super().__init__()
# #         self.pool = nn.AvgPool2d(kernel_size, **kwargs)

# #     def forward(self, input):
# #         real, imag = input.chunk(2, dim=1)
# #         return torch.cat([self.pool(real), self.pool(imag)], dim=1)
# class ComplexAvgPool2dV2(nn.Module):
#     def __init__(self, kernel_size, **kwargs):
#         super().__init__()
#         self.pool = nn.AvgPool2d(kernel_size, **kwargs)

#     def forward(self, input):
#         # input: [B, C, H, W, 2]
#         real = input[..., 0]
#         imag = input[..., 1]
#         out_real = self.pool(real)
#         out_imag = self.pool(imag)
#         return torch.stack([out_real, out_imag], dim=-1)

# # ## Complex Max Pooling
# # class ComplexMaxPool2dV2(nn.Module):
# #     def __init__(self, kernel_size, **kwargs):
# #         super().__init__()
# #         self.pool = nn.MaxPool2d(kernel_size, **kwargs)

# #     def forward(self, input):
# #         real, imag = input.chunk(2, dim=1)
# #         return torch.cat([self.pool(real), self.pool(imag)], dim=1)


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