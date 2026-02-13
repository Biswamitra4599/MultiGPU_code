#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 19 10:30:02 2019

@author: Sebastien M. Popoff


Based on https://openreview.net/forum?id=H1T2hmZAb
"""

import torch
from torch.nn import Module, Parameter, init
from torch.nn import Conv2d, Linear, BatchNorm1d, BatchNorm2d, Flatten
from torch.nn import ConvTranspose2d, ConvTranspose1d
from Src.complexRealFunctions import apply_complex, Complex_Real, complex_max_pool2d, complex_avg_pool2d, complex_opposite, \
    complex_flatten, complex_abs_sqr, complex_Crelu, complex_mul  # complex_eqrelu,
from Src.complexRealFunctions import complex_dropout, complex_dropout2d, complex_relu, complex_tanh, \
    complex_sigmoid  # zrelu
import numpy as np
import torch.nn as nn
# For 1D CNN
from torch.nn import Conv1d
from Src.complexRealFunctions import complex_max_pool1d



class ComplexDropout(Module):
    def __init__(self, p=0.5, CR_mode=False):
        super(ComplexDropout, self).__init__()
        self.p = p
        self.CR_mode = CR_mode

    def forward(self, input):
        if self.training:
            return complex_dropout(input, self.p, CR_mode=self.CR_mode)
        else:
            return input


class ComplexDropout2d(Module):
    def __init__(self, p=0.5, CR_mode=False):
        super(ComplexDropout2d, self).__init__()
        self.p = p
        self.CR_mode = CR_mode

    def forward(self, input):
        if self.training:
            return complex_dropout2d(input, self.p, CR_mode=self.CR_mode)
        else:
            return input


class ComplexMaxPool2d(Module):

    def __init__(self, kernel_size, stride=None, padding=0,
                 dilation=1, return_indices=False, ceil_mode=False, CR_mode=False):
        super(ComplexMaxPool2d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode
        self.return_indices = return_indices
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_max_pool2d(input, kernel_size=self.kernel_size,
                                  stride=self.stride, padding=self.padding,
                                  dilation=self.dilation, ceil_mode=self.ceil_mode,
                                  return_indices=self.return_indices, CR_mode=self.CR_mode)


class ComplexMaxPool1d(Module):

    def __init__(self, kernel_size, stride=None, padding=0,
                 dilation=1, return_indices=False, ceil_mode=False, CR_mode=False):
        super(ComplexMaxPool1d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode
        self.return_indices = return_indices
        self.CR_mode = CR_mode 

    def forward(self, input):
        return complex_max_pool1d(input, kernel_size=self.kernel_size,
                                  stride=self.stride, padding=self.padding,
                                  dilation=self.dilation, ceil_mode=self.ceil_mode,
                                  return_indices=self.return_indices, CR_mode=self.CR_mode)


class ComplexAvgPool2d(Module):

    def __init__(self, kernel_size, stride=None, padding=0,
                 return_indices=False, ceil_mode=False, CR_mode=False):
        super(ComplexAvgPool2d, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.ceil_mode = ceil_mode
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_avg_pool2d(input, kernel_size=self.kernel_size,
                                  stride=self.stride, padding=self.padding,
                                  ceil_mode=self.ceil_mode, CR_mode=self.CR_mode)


class ComplexReLU(Module):
    def __init__(self, CR_mode=False):
        super(ComplexReLU, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_relu(input, CR_mode=self.CR_mode)


class ComplexCReLU(Module):
    """
    = x if phase(x) is between 0 to pi/2; 0 otherwise
    """

    def __init__(self, CR_mode=False):
        super(ComplexCReLU, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, x):
        if self.CR_mode:
            x = Complex_Real(x.real, x.imag)
            phase = x.angle()
        else:
            phase = torch.angle(x)
        # Check whether phase <= pi/2
        le = torch.le(phase, np.pi / 2)
        # if phase <= pi/2, keep it in comp
        # if phase > pi/2, throw it away and set comp equal to 0
        # Check whether phase >= 0
        y = torch.zeros_like(x.real)
        x_r = torch.where(le, x.real, y)
        x_i = torch.where(le, x.imag, y)
        # if phase >= 0, keep it
        # if phase < 0, throw it away and set output equal to 0
        ge = torch.ge(phase, 0)  # We need to remove negative phases
        op_r = torch.where(ge, x_r, y)
        op_i = torch.where(ge, x_i, y)
        if CR_mode:
            return Complex_Real(op_r, op_i)
        else:
            return op_r + 1j * op_i


class ComplexEqReLU_ons(nn.Module):
    """
    EqReLU(x) = {
                    x - if angle(x) belongs to [-pi/2, pi/2]
                    0 - otherwise
                }

    In argand plane, if the complex number lies in 1st or 4th quadrant, its value is retained else set to zero.
    """

    def __init__(self, CR_mode=False):
        super(ComplexEqReLU_ons, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, x):
        if self.CR_mode:
            x = Complex_Real(x.real, x.imag)
        y = torch.zeros_like(x.real)
        x_r = torch.where(x.real >= 0, x.real, y)
        x_i = torch.where(x.real >= 0, x.imag, y)
        if CR_mode:
            return Complex_Real(x_r, x_i)
        else:
            return x_r + 1j * x_i


class ComplexModReLU_Unit_ons(nn.Module):
    """
    EqReLU(x) = {
                    x - if mag less than 1
                    0 - otherwise
                }
    """

    def __init__(self, CR_mode=False):
        super(ComplexModReLU_Unit_ons, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, x):
        if self.CR_mode:
            x = Complex_Real(x.real, x.imag)
            magnitude = x.abs()
        else:
            magnitude = torch.abs(x)
        le = torch.le(magnitude, 1.00)
        y = torch.zeros_like(x.real)
        x_r = torch.where(le, x.real, y)
        x_i = torch.where(le, x.imag, y)
        if CR_mode:
            return Complex_Real(x_r, x_i)
        else:
            return x_r + 1j * x_i


#
# class ComplexModReLU_angle(Module):
#     """
#     σmodReLU(z)=σReLU(∣z∣+b)exp(j*theta_z)
#     """
#
#     def __init__(self):
#         super(ComplexModReLU_angle, self).__init__()
#         self.weight = nn.Parameter(torch.rand(1))
#         self.weight.requires_grad = True
#
#     def forward(self, x):
#         mag = torch.abs(x)
#         sum_weight = torch.add(mag, self.weight)
#         relu_op = torch.relu(sum_weight)
#         angle = torch.atan2(x.imag, x.real)
#         op_ons = relu_op * (torch.cos(angle).type(torch.complex64) + 1j * torch.sin(angle).type(torch.complex64))
#         return op_ons

#
# class ComplexModReLU_Param_ons(Module):
#     """
#     σmodReLU(z)=σReLU(∣z∣+b)* z/(|z|+eps)
#     """
#
#     def __init__(self, CR_mode=False):
#         super(ComplexModReLU_Param_ons, self).__init__()
#         self.weight = nn.Parameter(torch.rand(1))
#         self.weight.requires_grad = True
#         self.CR_mode = CR_mode
#
#     def forward(self, x):
#         if self.CR_mode:
#             x = Complex_Real(x.real, x.imag)
#             mag = x.abs()
#         else:
#             mag = torch.abs(x)
#         sum_weight = torch.add(mag, self.weight)
#         relu_op = torch.relu(sum_weight)
#         if CR_mode:
#             op_ons = Complex_Real(op_ons.real, op_ons.imag)
#         else:
#             op_ons = relu_op.type(torch.complex64) * torch.div(x, mag + torch.finfo(torch.float32).eps)
#         return op_ons

#
# class ComplexMod_ReLU(Module):
#     """
#     = x if ampl(x) is greater than r (learnable); 0 otherwise
#     """
#
#     def __init__(self):
#         super(ComplexMod_ReLU, self).__init__()
#         self.weight = nn.Parameter(torch.randn(1))
#         self.weight.requires_grad = True
#
#     def forward(self, x):
#         relu_abs_clamp = torch.mul(self.weight,
#                                    self.weight) + 4 * torch.finfo(
#             torch.float32).eps  # As these functions make it always positive, giving a learnable negative offset
#         x_inter = torch.divide(x.abs(), relu_abs_clamp)
#         gt = torch.gt(x_inter, 1)
#         y = torch.zeros_like(x.abs())
#         op_abs_scaled = torch.where(gt, x_inter, y)
#         angle = torch.atan2(x.imag, x.real)
#         op_ons = torch.mul(op_abs_scaled, relu_abs_clamp) \
#                  * (torch.cos(angle).type(torch.complex64) + 1j * torch.sin(angle).type(torch.complex64))
#         return op_ons


# class Modrelu_approx(nn.Module):
#     "This preserves the phase and retain the same amplitude"
#
#     def __init__(self):
#         super(Modrelu_approx, self).__init__()
#         self.weight = nn.Parameter(torch.zeros(1) + 4 * torch.finfo(torch.float32).eps)
#
#     def forward(self, x):
#         relu_abs_clamp = torch.abs(
#             self.weight)  # As these functions make it always positive, giving a learnable negative offset
#         abs_relu_op = torch.div(torch.relu(x.abs() - relu_abs_clamp), torch.abs(x.abs() - relu_abs_clamp) \
#                                 + 4 * torch.finfo(torch.float32).eps)  # To avoid division by zero
#         op = torch.multiply(x, abs_relu_op)
#         return op


class ComplexSigmoid(Module):
    def __init__(self, CR_mode=False):
        super(ComplexSigmoid, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_sigmoid(input, CR_mode=self.CR_mode)

class ComplexTanh(Module):
    def __init__(self, CR_mode=False):
        super(ComplexTanh, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_tanh(input, CR_mode=self.CR_mode)

class ComplexConvTranspose2d(Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', CR_mode=False):
        super(ComplexConvTranspose2d, self).__init__()

        self.conv_tran_r = ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding,
                                           output_padding, groups, bias, dilation, padding_mode)
        self.conv_tran_i = ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding,
                                           output_padding, groups, bias, dilation, padding_mode)
        self.CR_mode = CR_mode

    def forward(self, input):
        return apply_complex(self.conv_tran_r, self.conv_tran_i, input, CR_mode=self.CR_mode)

class ComplexConvTranspose1d(Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', CR_mode=False):
        super(ComplexConvTranspose1d, self).__init__()

        self.conv_tran_r = ConvTranspose1d(in_channels, out_channels, kernel_size, stride, padding,
                                           output_padding, groups, bias, dilation, padding_mode)
        self.conv_tran_i = ConvTranspose1d(in_channels, out_channels, kernel_size, stride, padding,
                                           output_padding, groups, bias, dilation, padding_mode)
        self.CR_mode = CR_mode

    def forward(self, input):
        return apply_complex(self.conv_tran_r, self.conv_tran_i, input, CR_mode=self.CR_mode)

class ComplexConv2d(Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, CR_mode=False):
        super(ComplexConv2d, self).__init__()
        self.conv_r = Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_i = Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.CR_mode = CR_mode

    def forward(self, input):
        return apply_complex(self.conv_r, self.conv_i, input, CR_mode=self.CR_mode)

class ComplexConv1d(Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, CR_mode=False):
        super(ComplexConv1d, self).__init__()
        self.conv_r = Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_i = Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.CR_mode = CR_mode

    def forward(self, input):
        return apply_complex(self.conv_r, self.conv_i, input, CR_mode=self.CR_mode)

class ComplexLinear(Module):

    def __init__(self, in_features, out_features, CR_mode=False):
        super(ComplexLinear, self).__init__()
        self.fc_r = Linear(in_features, out_features)
        self.fc_i = Linear(in_features, out_features)
        self.CR_mode = CR_mode

    def forward(self, input):
        return apply_complex(self.fc_r, self.fc_i, input, CR_mode=self.CR_mode)

class NaiveComplexBatchNorm1d(Module):
    '''
    Naive approach to complex batch norm, perform batch norm independently on real and imaginary part.
    '''

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, \
                 track_running_stats=True):
        super(NaiveComplexBatchNorm1d, self).__init__()
        self.bn_r = BatchNorm1d(num_features, eps, momentum, affine, track_running_stats)
        self.bn_i = BatchNorm1d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, input):
        return self.bn_r(input.real).type(torch.complex64) + 1j * self.bn_i(input.imag).type(torch.complex64)

class NaiveComplexBatchNorm2d(Module):
    '''
    Naive approach to complex batch norm, perform batch norm independently on real and imaginary part.
    '''

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, \
                 track_running_stats=True):
        super(NaiveComplexBatchNorm2d, self).__init__()
        self.bn_r = BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.bn_i = BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, input):
        return self.bn_r(input.real).type(torch.complex64) + 1j * self.bn_i(input.imag).type(torch.complex64)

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
            self.weight = Parameter(torch.Tensor(num_features, 3))
            self.bias = Parameter(torch.Tensor(num_features, 2))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features, dtype=torch.complex64))
            self.register_buffer('running_covar', torch.zeros(num_features, 3))
            self.running_covar[:, 0] = 1.4142135623730951
            self.running_covar[:, 1] = 1.4142135623730951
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
            self.running_covar[:, 0] = 1.4142135623730951
            self.running_covar[:, 1] = 1.4142135623730951
            self.num_batches_tracked.zero_()

    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            init.constant_(self.weight[:, :2], 1.4142135623730951)
            init.zeros_(self.weight[:, 2])
            init.zeros_(self.bias)

class ComplexBatchNorm2d(_ComplexBatchNorm):
    def __init__(self, CR_mode=False):
        super(ComplexBatchNorm2d, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        exponential_average_factor = 0.0
        if self.CR_mode:
            input = Complex_Real(input.real, input.imag)

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        if self.training or (not self.training and not self.track_running_stats):
            # calculate mean of real and imaginary part
            # mean does not support automatic differentiation for outputs with complex dtype.
            mean_r = input.real.mean([0, 2, 3]).type(torch.complex64)
            mean_i = input.imag.mean([0, 2, 3]).type(torch.complex64)
            mean = mean_r + 1j * mean_i
        else:
            mean = self.running_mean

        if self.training and self.track_running_stats:
            # update running mean
            with torch.no_grad():
                self.running_mean = exponential_average_factor * mean \
                                    + (1 - exponential_average_factor) * self.running_mean

        input = input - mean[None, :, None, None]

        if self.training or (not self.training and not self.track_running_stats):
            # Elements of the covariance matrix (biased for train)
            n = input.numel() / input.size(1)
            Crr = 1. / n * input.real.pow(2).sum(dim=[0, 2, 3]) + self.eps
            Cii = 1. / n * input.imag.pow(2).sum(dim=[0, 2, 3]) + self.eps
            Cri = (input.real.mul(input.imag)).mean(dim=[0, 2, 3])
        else:
            Crr = self.running_covar[:, 0] + self.eps
            Cii = self.running_covar[:, 1] + self.eps
            Cri = self.running_covar[:, 2]  # +self.eps

        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.running_covar[:, 0] = exponential_average_factor * Crr * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 0]

                self.running_covar[:, 1] = exponential_average_factor * Cii * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 1]

                self.running_covar[:, 2] = exponential_average_factor * Cri * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 2]

        # calculate the inverse square root the covariance matrix
        det = Crr * Cii - Cri.pow(2)
        s = torch.sqrt(det)
        t = torch.sqrt(Cii + Crr + 2 * s)
        inverse_st = 1.0 / (s * t)
        Rrr = (Cii + s) * inverse_st
        Rii = (Crr + s) * inverse_st
        Rri = -Cri * inverse_st

        input = (Rrr[None, :, None, None] * input.real + Rri[None, :, None, None] * input.imag).type(torch.complex64) \
                + 1j * (Rii[None, :, None, None] * input.imag + Rri[None, :, None, None] * input.real).type(
            torch.complex64)

        if self.affine:
            input = (self.weight[None, :, 0, None, None] * input.real + self.weight[None, :, 2, None,
                                                                        None] * input.imag + \
                     self.bias[None, :, 0, None, None]).type(torch.complex64) \
                    + 1j * (self.weight[None, :, 2, None, None] * input.real + self.weight[None, :, 1, None,
                                                                               None] * input.imag + \
                            self.bias[None, :, 1, None, None]).type(torch.complex64)

        return input

class ComplexBatchNorm1d(_ComplexBatchNorm):

    def forward(self, input):
        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        if self.training or (not self.training and not self.track_running_stats):
            # calculate mean of real and imaginary part
            mean_r = input.real.mean([0, 2]).type(torch.complex64)
            mean_i = input.imag.mean([0, 2]).type(torch.complex64)
            mean = mean_r + 1j * mean_i
        else:
            mean = self.running_mean

        if self.training and self.track_running_stats:
            # update running mean
            with torch.no_grad():
                self.running_mean = exponential_average_factor * mean \
                                    + (1 - exponential_average_factor) * self.running_mean

        input = input - mean[None, :, None]

        if self.training or (not self.training and not self.track_running_stats):
            # Elements of the covariance matrix (biased for train)
            n = input.numel() / input.size(1)
            Crr = 1. / n * input.real.pow(2).sum(dim=[0, 2]) + self.eps
            Cii = 1. / n * input.imag.pow(2).sum(dim=[0, 2]) + self.eps
            Cri = (input.real.mul(input.imag)).mean(dim=[0, 2])
        else:
            Crr = self.running_covar[:, 0] + self.eps
            Cii = self.running_covar[:, 1] + self.eps
            Cri = self.running_covar[:, 2]

        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.running_covar[:, 0] = exponential_average_factor * Crr * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 0]

                self.running_covar[:, 1] = exponential_average_factor * Cii * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 1]

                self.running_covar[:, 2] = exponential_average_factor * Cri * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 2]

        # calculate the inverse square root the covariance matrix
        det = Crr * Cii - Cri.pow(2)
        s = torch.sqrt(det)
        t = torch.sqrt(Cii + Crr + 2 * s)
        inverse_st = 1.0 / (s * t)
        Rrr = (Cii + s) * inverse_st
        Rii = (Crr + s) * inverse_st
        Rri = -Cri * inverse_st

        input = (Rrr[None, :, None] * input.real + Rri[None, :, None] * input.imag).type(torch.complex64) \
                + 1j * (Rii[None, :, None] * input.imag + Rri[None, :, None] * input.real).type(torch.complex64)

        if self.affine:
            input = (self.weight[None, :, 0, None] * input.real + self.weight[None, :, 2, None] * input.imag + \
                     self.bias[None, :, 0, None]).type(torch.complex64) \
                    + 1j * (self.weight[None, :, 2, None] * input.real + self.weight[None, :, 1, None] * input.imag + \
                            self.bias[None, :, 1, None]).type(torch.complex64)

        return input

class ComplexGRUCell(Module):
    """
    A GRU cell for complex-valued inputs
    """

    def __init__(self, input_length=10, hidden_length=20):
        super(ComplexGRUCell, self).__init__()
        self.input_length = input_length
        self.hidden_length = hidden_length

        # reset gate components
        self.linear_reset_w1 = ComplexLinear(self.input_length, self.hidden_length)
        self.linear_reset_r1 = ComplexLinear(self.hidden_length, self.hidden_length)

        self.linear_reset_w2 = ComplexLinear(self.input_length, self.hidden_length)
        self.linear_reset_r2 = ComplexLinear(self.hidden_length, self.hidden_length)

        # update gate components
        self.linear_gate_w3 = ComplexLinear(self.input_length, self.hidden_length)
        self.linear_gate_r3 = ComplexLinear(self.hidden_length, self.hidden_length)

        self.activation_gate = ComplexSigmoid()
        self.activation_candidate = ComplexTanh()

    def reset_gate(self, x, h):
        x_1 = self.linear_reset_w1(x)
        h_1 = self.linear_reset_r1(h)
        # gate update
        reset = self.activation_gate(x_1 + h_1)
        return reset

    def update_gate(self, x, h):
        x_2 = self.linear_reset_w2(x)
        h_2 = self.linear_reset_r2(h)
        z = self.activation_gate(h_2 + x_2)
        return z

    def update_component(self, x, h, r):
        x_3 = self.linear_gate_w3(x)
        h_3 = r * self.linear_gate_r3(h)  # element-wise multiplication
        gate_update = self.activation_candidate(x_3 + h_3)
        return gate_update

    def forward(self, x, h):
        # Equation 1. reset gate vector
        r = self.reset_gate(x, h)

        # Equation 2: the update gate - the shared update gate vector z
        z = self.update_gate(x, h)

        # Equation 3: The almost output component
        n = self.update_component(x, h, r)

        # Equation 4: the new hidden state
        h_new = (1 + complex_opposite(z)) * n + z * h  # element-wise multiplication

        return h_new

class ComplexBNGRUCell(Module):
    """
    A BN-GRU cell for complex-valued inputs
    """

    def __init__(self, input_length=10, hidden_length=20):
        super(ComplexBNGRUCell, self).__init__()
        self.input_length = input_length
        self.hidden_length = hidden_length

        # reset gate components
        self.linear_reset_w1 = ComplexLinear(self.input_length, self.hidden_length)
        self.linear_reset_r1 = ComplexLinear(self.hidden_length, self.hidden_length)

        self.linear_reset_w2 = ComplexLinear(self.input_length, self.hidden_length)
        self.linear_reset_r2 = ComplexLinear(self.hidden_length, self.hidden_length)

        # update gate components
        self.linear_gate_w3 = ComplexLinear(self.input_length, self.hidden_length)
        self.linear_gate_r3 = ComplexLinear(self.hidden_length, self.hidden_length)

        self.activation_gate = ComplexSigmoid()
        self.activation_candidate = ComplexTanh()

        self.bn = ComplexBatchNorm2d(1)

    def reset_gate(self, x, h):
        x_1 = self.linear_reset_w1(x)
        h_1 = self.linear_reset_r1(h)
        # gate update
        reset = self.activation_gate(self.bn(x_1) + self.bn(h_1))
        return reset

    def update_gate(self, x, h):
        x_2 = self.linear_reset_w2(x)
        h_2 = self.linear_reset_r2(h)
        z = self.activation_gate(self.bn(h_2) + self.bn(x_2))
        return z

    def update_component(self, x, h, r):
        x_3 = self.linear_gate_w3(x)
        h_3 = r * self.bn(self.linear_gate_r3(h))  # element-wise multiplication
        gate_update = self.activation_candidate(self.bn(self.bn(x_3) + h_3))
        return gate_update

    def forward(self, x, h):
        # Equation 1. reset gate vector
        r = self.reset_gate(x, h)

        # Equation 2: the update gate - the shared update gate vector z
        z = self.update_gate(x, h)

        # Equation 3: The almost output component
        n = self.update_component(x, h, r)

        # Equation 4: the new hidden state
        h_new = (1 + complex_opposite(z)) * n + z * h  # element-wise multiplication

        return h_new

# Our function
class ComplexFlatten(Module):
    def __init__(self, CR_mode=False):
        super(ComplexFlatten, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_flatten(input, CR_mode=self.CR_mode)

# Our function
class ComplextoAbssqr(Module):
    def __init__(self, CR_mode=False):
        super(ComplextoAbssqr, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        return complex_abs_sqr(input, CR_mode=self.CR_mode)

class ComplextoComplex(Module):
    def __init__(self, CR_mode=False):
        super(ComplextoComplex, self).__init__()
        self.CR_mode = CR_mode

    def forward(self, input):
        if self.CR_mode:
            return Complex_Real(input.real, input.imag)
        else:
            return input

class _Phasepreserve_ComplexBatchNorm(Module):

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True):
        super(_Phasepreserve_ComplexBatchNorm, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        if self.affine:
            self.weight = Parameter(torch.Tensor(num_features, 1))
            self.bias = Parameter(torch.Tensor(num_features, 2))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features, dtype=torch.complex64))
            self.register_buffer('running_covar', torch.zeros(num_features, 3))
            self.running_covar[:, 0] = 1.4142135623730951
            self.running_covar[:, 1] = 1.4142135623730951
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
            self.running_covar[:, 0] = 1.4142135623730951
            self.running_covar[:, 1] = 1.4142135623730951
            self.num_batches_tracked.zero_()

    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            init.constant_(self.weight[:, 0], 1.4142135623730951)
            init.zeros_(self.bias)

class Phasepreserve_ComplexBatchNorm2d(_Phasepreserve_ComplexBatchNorm):

    def forward(self, input):
        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:  # use cumulative moving average
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:  # use exponential moving average
                    exponential_average_factor = self.momentum

        if self.training or (not self.training and not self.track_running_stats):
            # calculate mean of real and imaginary part
            # mean does not support automatic differentiation for outputs with complex dtype.
            mean_r = input.real.mean([0, 2, 3]).type(torch.complex64)
            mean_i = input.imag.mean([0, 2, 3]).type(torch.complex64)
            mean = mean_r + 1j * mean_i
        else:
            mean = self.running_mean

        if self.training and self.track_running_stats:
            # update running mean
            with torch.no_grad():
                self.running_mean = exponential_average_factor * mean \
                                    + (1 - exponential_average_factor) * self.running_mean

        input = input - mean[None, :, None, None]

        if self.training or (not self.training and not self.track_running_stats):
            # Elements of the covariance matrix (biased for train)
            n = input.numel() / input.size(1)
            Crr = 1. / n * input.real.pow(2).sum(dim=[0, 2, 3]) + self.eps
            Cii = 1. / n * input.imag.pow(2).sum(dim=[0, 2, 3]) + self.eps
            Cri = (input.real.mul(input.imag)).mean(dim=[0, 2, 3])
        else:
            Crr_old = self.running_covar[:, 0] + self.eps
            Cii_old = self.running_covar[:, 1] + self.eps
            Cri_old = self.running_covar[:, 2]  # +self.eps
            Crr = torch.sqrt(Crr_old.pow(2) + Cii_old.pow(2))
            Cii = torch.sqrt(Crr_old.pow(2) + Cii_old.pow(2))
            Cri = torch.zeros_like(Cri_old)

        if self.training and self.track_running_stats:
            with torch.no_grad():
                self.running_covar[:, 0] = exponential_average_factor * Crr * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 0]

                self.running_covar[:, 1] = exponential_average_factor * Cii * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 1]

                self.running_covar[:, 2] = exponential_average_factor * Cri * n / (n - 1) \
                                           + (1 - exponential_average_factor) * self.running_covar[:, 2]

        # calculate the inverse square root the covariance matrix
        det = Crr * Cii - Cri.pow(2)
        s = torch.sqrt(det)
        t = torch.sqrt(Cii + Crr + 2 * s)
        inverse_st = 1.0 / (s * t)
        Rrr = (Cii + s) * inverse_st
        Rii = (Crr + s) * inverse_st
        Rri = -Cri * inverse_st

        input = (Rrr[None, :, None, None] * input.real) \
                + 1j * (Rii[None, :, None, None] * input.imag)

        if self.affine:
            input = (self.weight[None, :, 0, None, None] * input.real + \
                     self.bias[None, :, 0, None, None]).type(torch.complex64) \
                    + 1j * (self.weight[None, :, 0, None, None] * input.imag + \
                            self.bias[None, :, 1, None, None]).type(torch.complex64)

        return input
    
# class ComplexMSEloss(Module):
#     '''
#     Computs the loss by subtracting real part and imaginary part.
#     '''
#     def __init__(self,  CR_mode=False):
#         super(ComplexMSEloss, self).__init__()
#         self.CR_mode = CR_mode


#     def forward(self, predicted, target):

#         loss = complex_MSE_loss()
#         loss_r = loss(predicted.real, target.real)
#         loss_i = loss(predicted.imag, target.imag)

#         return (loss_r + loss_i)/2

if __name__ == '__main__':
    import traceback
    import random
    import os

    from model_utils.model_utils_ons import seed_torch
    from configs_ons.utils_ons import compare_tensors


    def seed_torch_here(seed_flag=True, seed_now=None):
        if seed_now == None:
            seed_now = np.random.randint(5000)
        if seed_flag:
            seed_torch(seed_now)
            print('Seed:', seed_now)


    def zero_grad(input):
        input.grad.data.zero_()


    if 1:
        # Sample network with demo data (for Complex Network)
        import torch
        import torch.nn as nn

        seed_flag = True
        seed_now = None
        seed_torch_here(seed_flag, seed_now)
        optim = 'SGD'

        n_input, n_hidden, n_out, batch_size, learning_rate = 10, 15, 1, 100, 0.01
        data_x_real = torch.randn(batch_size, n_input)
        data_x_imag = torch.randn(batch_size, n_input)
        data_x = torch.complex(data_x_real, data_x_imag)
        data_y = (torch.rand(size=(batch_size, 1)) < 0.5).float()
        print(data_x.size())
        print(data_y.size())

        # Default (in complex domain)
        init_state = torch.get_rng_state()
        model = nn.Sequential(ComplexLinear(n_input, n_hidden),
                              ComplexReLU(),
                              ComplexLinear(n_hidden, n_out),
                              ComplexSigmoid(),
                              ComplextoAbssqr())
        print(model)
        print(data_x.type())
        loss_function = nn.MSELoss()
        if optim == 'SGD':
            optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        elif optim == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


        losses = []
        for epoch in range(5000):
            pred_y = model(data_x)
            loss = loss_function(pred_y, data_y)
            losses.append(loss.item())

            model.zero_grad()
            loss.backward()

            optimizer.step()
        import matplotlib.pyplot as plt

        plt.plot(losses)
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.title("Learning rate (Inherent Complex) %f" % (learning_rate))
        plt.show()

        # In Real domain (CR_mode = True)
        torch.set_rng_state(init_state)
        data_x = Complex_Real(data_x.real, data_x.imag)
        model_CR = nn.Sequential(ComplexLinear(n_input, n_hidden, CR_mode=True),
                              ComplexReLU(CR_mode=True),
                              ComplexLinear(n_hidden, n_out, CR_mode=True),
                              ComplexSigmoid(CR_mode=True),
                              ComplextoAbssqr(CR_mode=True))
        print(model)
        print(data_x.type())
        loss_function = nn.MSELoss()
        if optim == 'SGD':
            optimizer = torch.optim.SGD(model_CR.parameters(), lr=learning_rate)
        elif optim == 'Adam':
            optimizer = torch.optim.Adam(model_CR.parameters(), lr=learning_rate)

        losses_real = []
        for epoch in range(5000):
            pred_y = model_CR(data_x)
            loss = loss_function(pred_y, data_y)
            losses_real.append(loss.item())

            model_CR.zero_grad()
            loss.backward()

            optimizer.step()

        import matplotlib.pyplot as plt

        plt.plot(losses_real)
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.title("Learning rate (Real) %f" % (learning_rate))
        plt.show()
        if losses == losses_real:
            print("The lists l1 and l2 are the same")
        else:
            print('Not same')


        print('')

    if 0:
        # Sample network with demo data (for Real Network)
        import torch
        import torch.nn as nn

        n_input, n_hidden, n_out, batch_size, learning_rate = 10, 15, 1, 100, 0.01
        data_x = torch.randn(batch_size, n_input)
        data_y = (torch.rand(size=(batch_size, 1)) < 0.5).float()
        print(data_x.size())
        print(data_y.size())

        model = nn.Sequential(nn.Linear(n_input, n_hidden),
                              nn.ReLU(),
                              nn.Linear(n_hidden, n_out),
                              nn.Sigmoid())
        print(model)
        loss_function = nn.MSELoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

        losses = []
        for epoch in range(5000):
            pred_y = model(data_x)
            loss = loss_function(pred_y, data_y)
            losses.append(loss.item())

            model.zero_grad()
            loss.backward()

            optimizer.step()
        import matplotlib.pyplot as plt

        plt.plot(losses)
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.title("Learning rate %f" % (learning_rate))
        plt.show()

    if 0:
        inspect_gradient = True
        seed_flag = True
        seed_now = None
        seed_torch_here(seed_flag, seed_now)
        init0_state = torch.random.get_rng_state()
        # Case: Inhernet Complex
        CR_mode = False
        input = torch.randn(80, 20, 110, 110) + 1j * torch.randn(80, 20, 110, 110)
        # input = torch.randn(10, 20, 400) + 1j * torch.randn(10, 20, 400)  # 1D CNN
        # seed_torch_here(seed_flag, seed_now)
        init_state = torch.get_rng_state()
        # print(torch.equal(init0_state, init_state))

        input.requires_grad_(requires_grad=True)
        # Layer
        output = input
        conv2d_flag = True
        avgpool2d_flag = True
        zrelu_flag = True
        crelu_flag = True
        eqrelu_flag = True
        modrelu_unit_flag = True
        conv2dtranspose_flag = True
        dropout2d_flag = True
        maxpool2d_flag = True
        flatten_flag = True
        conv1d_flag = True
        dropout_flag = True
        conv1dtranspose_flag = True
        maxpool1d_flag = True
        linear_flag = True

        if conv2d_flag:  # Average pool 2d
            layer = ComplexConv2d(20, 20, kernel_size=3, CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Conv2D')
        if avgpool2d_flag:  # Average pool 2d
            layer = ComplexAvgPool2d(kernel_size=2, CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Avg_pool2D')
        if zrelu_flag:  # ZReLU
            layer = ComplexReLU(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: ZReLU')
        if eqrelu_flag:  # EqReLU
            layer = ComplexEqReLU_ons(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: EqReLU')
        if conv2dtranspose_flag:  # Average pool 2d
            layer = ComplexConvTranspose2d(20, 20, kernel_size=3, CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Conv2D transpose')
        if modrelu_unit_flag:  # ModReLU with unit scale
            layer = ComplexModReLU_Unit_ons(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: ModReLU_unit')
        if crelu_flag:  # CReLU
            layer = ComplexCReLU(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: CReLU')
        if dropout2d_flag:  # Dropout 2d
            layer = ComplexDropout2d(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Dropout 2d')
        if maxpool2d_flag:  # Maxpool2d
            layer = ComplexMaxPool2d(2, CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Maxpool2d')
        if flatten_flag:  # Flatten
            layer = ComplexFlatten(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Flattening')
        if linear_flag:  # Flatten
            ip_size = output.real.size()
            layer = ComplexLinear(ip_size[-1], ip_size[-1], CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Linear')
        # Convert to 1D
        output = torch.unsqueeze(output, 1)
        if conv1d_flag:  # Average pool 2d
            layer = ComplexConv1d(1, 20, kernel_size=3, CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Conv1D')
        if dropout_flag:  # Dropout 2d
            layer = ComplexDropout(CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Dropout 1d')
        if conv1dtranspose_flag:  # Average pool 2d
            layer = ComplexConvTranspose1d(20, 20, kernel_size=3, CR_mode=CR_mode)
            output = layer(output)
            print('Layer: Conv1D transpose')
        if maxpool1d_flag:  # Maxpool1d
            output = complex_max_pool1d(output, 2, CR_mode=CR_mode)
            print('Layer: Maxpool1d')

        # print(input, output)
        # Gradient
        output = torch.sqrt(
            complex_mul(output.conj(), output, CR_mode=CR_mode).real + 1e-10)
        if inspect_gradient:
            output.backward(torch.ones_like(output))
            dx = input.grad.clone()
        # print("input.grad :", dx)
        #

        # Real based Complex
        # seed_torch_here(seed_flag, seed_now)

        # torch.random.set_rng_state(initial_state)
        CR_mode = True

        # ip_real = ip_real.numpy()
        # ip_imag = ip_imag.numpy()
        input2 = Complex_Real(input.detach().clone().real, input.detach().clone().imag)  # Not working for dropout
        # input3 = torch.randn(10, 20, 400, 400) + 1j * torch.randn(10, 20, 400, 400)
        # input2 = torch.randn(10, 20, 400) + 1j * torch.randn(10, 20, 400) # 1D CNN
        # print(input2.real.grad, input2.imag.grad)
        input_custom = Complex_Real(input2.real, input2.imag)
        input_custom.requires_grad_(requires_grad=True)
        # print("Unknown comparison")
        # compare_tensors(input_custom.as_complex(), input3)
        torch.set_rng_state(init_state)
        # Layer
        output2 = input_custom
        if conv2d_flag:
            layer = ComplexConv2d(20, 20, kernel_size=3, CR_mode=CR_mode)
            output2 = layer(output2)
            print(output2.is_complex())
            print('CR:Layer: Conv2D')
        if avgpool2d_flag:  # Average pool 2d
            layer = ComplexAvgPool2d(kernel_size=2, CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR:Layer: Avg_pool2D')
        if zrelu_flag:  # CReLU
            layer = ComplexReLU(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR:Layer: ReLU')
        if eqrelu_flag:  # ZReLU
            layer = ComplexEqReLU_ons(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR:Layer: EqReLU')
        if conv2dtranspose_flag:  # Average pool 2d
            layer = ComplexConvTranspose2d(20, 20, kernel_size=3, CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR:Layer: Conv2D transpose')
        if modrelu_unit_flag:  # ModReLU with unit scale
            layer = ComplexModReLU_Unit_ons(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR:Layer: ModReLU_unit')
        if crelu_flag:  # CReLU
            layer = ComplexCReLU(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: CReLU')
        if dropout2d_flag:  # Dropout2d
            layer = ComplexDropout2d(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Dropout 2d')
        if maxpool2d_flag:  # Maxpool2d
            layer = ComplexMaxPool2d(2, CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Maxpool2d')
        if flatten_flag:  # Flatten
            layer = ComplexFlatten(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Flattening')
        if linear_flag:  # Flatten
            ip_size = output2.real.size()
            layer = ComplexLinear(ip_size[-1], ip_size[-1], CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Linear')
        # Convert to 1 D
        output2 = Complex_Real(torch.unsqueeze(output2.real, 1), torch.unsqueeze(output2.imag, 1))
        if conv1d_flag:  # Average pool 2d
            layer = ComplexConv1d(1, 20, kernel_size=3, CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Conv1D')
        if dropout_flag:  # Dropout 2d
            layer = ComplexDropout(CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Dropout 1d')
        if conv1dtranspose_flag:  # Average pool 2d
            layer = ComplexConvTranspose1d(20, 20, kernel_size=3, CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Conv1D transpose')
        if maxpool1d_flag:  # Maxpool1d
            layer = ComplexMaxPool1d(2, CR_mode=CR_mode)
            output2 = layer(output2)
            print('CR: Layer: Maxpool1d')

        # print(input_custom.as_complex(), output2.as_complex())
        # Gradient
        print(output2.is_complex())
        output2 = torch.sqrt(
            complex_mul(output2.conj(), output2, CR_mode=CR_mode).real + 1e-10)
        if inspect_gradient:
            output2.backward(torch.ones_like(output2))
            dx2 = Complex_Real(input_custom.real.grad.clone(), input_custom.imag.grad.clone()).as_complex()
        print("Input comparison")
        compare_tensors(input, input_custom.as_complex())
        print("Output comparison")
        compare_tensors(output, output2)
        if inspect_gradient:
            print("Gradient comparison")
            compare_tensors(dx, dx2)
