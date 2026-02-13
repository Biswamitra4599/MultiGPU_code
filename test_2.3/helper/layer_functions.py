import torch
import torch.nn as nn
import torch.nn.functional as F
from . import activation_functions as actf
from torch.nn import Module, Parameter, init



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


class _ComplexBatchNorm(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True):
        super(_ComplexBatchNorm, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        if self.affine:
            self.weight = Parameter(torch.Tensor(num_features,3))
            self.bias = Parameter(torch.Tensor(num_features,2))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features, dtype = torch.complex64))
            self.register_buffer('running_covar', torch.zeros(num_features,3))
            self.running_covar[:,0] = 1.4142135623730951
            self.running_covar[:,1] = 1.4142135623730951
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_parameter('running_mean', None)
            self.register_parameter('running_covar', None)
            self.register_parameter('num_batches_tracked', None)
        self.reset_parameters()

    def reset_running_stats(self):
        if self.track_running_stats:
            self.running_mean.zero_()
            self.running_covar.zero_()
            self.running_covar[:,0] = 1.4142135623730951
            self.running_covar[:,1] = 1.4142135623730951
            self.num_batches_tracked.zero_()

    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            init.constant_(self.weight[:,:2],1.4142135623730951)
            init.zeros_(self.weight[:,2])
            init.zeros_(self.bias)


class ComplexBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        if self.affine:
            self.weight = nn.Parameter(torch.Tensor(num_features, 2, 2))  # 2x2 weight per channel
            self.bias = nn.Parameter(torch.Tensor(num_features, 2))       # bias per channel (real, imag)
            nn.init.eye_(self.weight)  # initialize as identity
            nn.init.zeros_(self.bias)

        if self.track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features, 2))
            self.register_buffer("running_covar", torch.zeros(num_features, 3))
            self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, input):
        # input shape: (N, C, H, W, 2) -> stacked complex [real, imag]
        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            self.num_batches_tracked += 1
            if self.momentum is None:
                exponential_average_factor = 1.0 / float(self.num_batches_tracked)
            else:
                exponential_average_factor = self.momentum

        if self.training or (not self.training and not self.track_running_stats):
            mean_r = input[...,0].mean([0, 2, 3])
            mean_i = input[...,1].mean([0, 2, 3])
            mean = torch.stack([mean_r, mean_i], dim=-1)  # (C,2)
        else:
            mean = self.running_mean

        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.running_mean = exponential_average_factor * mean + \
                                    (1 - exponential_average_factor) * self.running_mean

        input = input - mean[None, :, None, None, :]  # center

        if self.training or (not self.training and not self.track_running_stats):
            n = input.numel() / (input.size(1) * 2)  # per channel count
            Crr = 1./n * input[...,0].pow(2).sum([0,2,3]) + self.eps
            Cii = 1./n * input[...,1].pow(2).sum([0,2,3]) + self.eps
            Cri = (input[...,0] * input[...,1]).mean([0,2,3])
        else:
            Crr = self.running_covar[:,0] + self.eps
            Cii = self.running_covar[:,1] + self.eps
            Cri = self.running_covar[:,2]

        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.running_covar[:,0] = exponential_average_factor * Crr * n / (n-1) + \
                                          (1 - exponential_average_factor) * self.running_covar[:,0]
                self.running_covar[:,1] = exponential_average_factor * Cii * n / (n-1) + \
                                          (1 - exponential_average_factor) * self.running_covar[:,1]
                self.running_covar[:,2] = exponential_average_factor * Cri * n / (n-1) + \
                                          (1 - exponential_average_factor) * self.running_covar[:,2]

        # inverse sqrt of covariance
        det = Crr*Cii - Cri.pow(2)
        s = torch.sqrt(det)
        t = torch.sqrt(Cii + Crr + 2*s)
        inverse_st = 1.0 / (s * t)
        Rrr = (Cii + s) * inverse_st
        Rii = (Crr + s) * inverse_st
        Rri = -Cri * inverse_st

        x_r = Rrr[None,:,None,None]*input[...,0] + Rri[None,:,None,None]*input[...,1]
        x_i = Rii[None,:,None,None]*input[...,1] + Rri[None,:,None,None]*input[...,0]
        input = torch.stack([x_r, x_i], dim=-1)

        if self.affine:
            # apply affine transform: [C,2,2] matrix and [C,2] bias
            W = self.weight    # (C,2,2)
            b = self.bias      # (C,2)
            x_r = W[:,0,0][None,:,None,None]*input[...,0] + W[:,0,1][None,:,None,None]*input[...,1] + b[:,0][None,:,None,None]
            x_i = W[:,1,0][None,:,None,None]*input[...,0] + W[:,1,1][None,:,None,None]*input[...,1] + b[:,1][None,:,None,None]
            input = torch.stack([x_r, x_i], dim=-1)

        return input

class ComplexBatchNorm1d(_ComplexBatchNorm):
    '''
    Complex BatchNorm for stacked representation: input[...,0] = real, input[...,1] = imag
    '''

    def forward(self, input):
        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:  # cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # exponential moving average
                    exponential_average_factor = self.momentum

        # === mean ===
        if self.training or (not self.training and not self.track_running_stats):
            mean_r = input[...,0].mean([0, 2, 3])
            mean_i = input[...,1].mean([0, 2, 3])
        else:
            mean_r = self.running_mean[...,0]
            mean_i = self.running_mean[...,1]

        # subtract mean
        input_r = input[...,0] - mean_r[None, :, None]
        input_i = input[...,1] - mean_i[None, :, None]

        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.running_mean[...,0] = (
                    exponential_average_factor * mean_r
                    + (1 - exponential_average_factor) * self.running_mean[...,0]
                )
                self.running_mean[...,1] = (
                    exponential_average_factor * mean_i
                    + (1 - exponential_average_factor) * self.running_mean[...,1]
                )

        # === covariance matrix ===
        if self.training or (not self.training and not self.track_running_stats):
            n = input.numel() / input.size(1) / 2  # /2 because stacked (real, imag)
            Crr = input_r.var([0,2], unbiased=False) + self.eps
            Cii = input_i.var([0,2], unbiased=False) + self.eps
            Cri = (input_r * input_i).mean([0,2])
        else:
            Crr = self.running_covar[:,0] + self.eps
            Cii = self.running_covar[:,1] + self.eps
            Cri = self.running_covar[:,2]

        if self.training and self.track_running_stats:
            self.running_covar[:,0] = exponential_average_factor * Crr * n / (n - 1) \
                                      + (1 - exponential_average_factor) * self.running_covar[:,0]
            self.running_covar[:,1] = exponential_average_factor * Cii * n / (n - 1) \
                                      + (1 - exponential_average_factor) * self.running_covar[:,1]
            self.running_covar[:,2] = exponential_average_factor * Cri * n / (n - 1) \
                                      + (1 - exponential_average_factor) * self.running_covar[:,2]

        # === whitening transform ===
        det = Crr * Cii - Cri.pow(2)
        s = torch.sqrt(det)
        t = torch.sqrt(Cii + Crr + 2 * s)
        inverse_st = 1.0 / (s * t)

        Rrr = (Cii + s) * inverse_st
        Rii = (Crr + s) * inverse_st
        Rri = -Cri * inverse_st

        out_r = Rrr[None,:,None] * input_r + Rri[None,:,None] * input_i
        out_i = Rii[None,:,None] * input_i + Rri[None,:,None] * input_r

        # === affine ===
        if self.affine:
            w_rr, w_ii, w_ri = self.weight[:,0], self.weight[:,1], self.weight[:,2]
            b_r, b_i = self.bias[:,0], self.bias[:,1]

            out_r = w_rr[None,:,None]*out_r + w_ri[None,:,None]*out_i + b_r[None,:,None]
            out_i = w_ri[None,:,None]*out_r + w_ii[None,:,None]*out_i + b_i[None,:,None]

        # stack back
        out = torch.stack([out_r, out_i], dim=-1)
        return out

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

class ComplexLayerNormV2(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        self.ln_r = nn.LayerNorm(normalized_shape, eps, elementwise_affine)
        self.ln_i = nn.LayerNorm(normalized_shape, eps, elementwise_affine)

    def forward(self, input):
        # input: [..., 2]
        real = input[..., 0]
        imag = input[..., 1]
        out_real = self.ln_r(real)
        out_imag = self.ln_i(imag)
        return torch.stack([out_real, out_imag], dim=-1)

    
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