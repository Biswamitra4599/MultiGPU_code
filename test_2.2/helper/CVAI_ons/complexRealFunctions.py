#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
@author: MMMR
"""

from torch.nn.functional import relu, max_pool2d, avg_pool2d, dropout, dropout2d, interpolate, sigmoid, tanh, \
    adaptive_avg_pool2d, max_pool1d
import torch
import numpy as np
import torch.nn.functional as F
import math
from torch import nn


class Complex_Real:
    def __init__(self, real, imag):
        self.real = real
        self.imag = imag
        self.requires_grad = [self.real.requires_grad, self.imag.requires_grad]
        self.shape = self.real.shape

    def abs(self): # Not same as complex abs
        return torch.sqrt(torch.square(self.real) + torch.square(self.imag))

    def abs_sqr(self): # Not same as complex abs
        return torch.sqrt(torch.square(self.real) + torch.square(self.imag))

    def angle(self):
        return torch.atan2(self.imag, self.real)

    def conj(self):
        return Complex_Real(self.real, -self.imag)

    def sizeRI(self):
        return self.real.size(), self.imag.size()
    
    def size(self,idx=None):
        if idx is None:
            return self.sizeRI()[0]
        else:    
            return self.sizeRI()[0][idx]     # Similar to complex size
    
    def to(self, device=None):
        return Complex_Real(self.real.to(device=device), self.imag.to(device=device))
        
    def sum(self):
        return Complex_Real(self.real.sum(), self.imag.sum())

    def mean(self):
        return Complex_Real(self.real.mean(), self.imag.mean())

    def flatten(self):
        return Complex_Real(torch.flatten(self.real), torch.flatten(self.imag))
    
    def view(self, axis1, axis2):
        return Complex_Real(self.real.view(axis1,axis2), self.imag.view(axis1,axis2))

    def type(self):
        return "Custom Complex to Real: {} {}".format(self.real.type(), self.imag.type())

    def is_complex(self):
        print('This is Custom Complex')
        return True

    def requires_grad_(self, requires_grad=True):  # Note the change in notation
        self.real.requires_grad_(requires_grad)
        self.imag.requires_grad_(requires_grad)
        self.requires_grad = [self.real.requires_grad, self.imag.requires_grad]

    def as_complex(self):
        return self.real.type(torch.complex64) + 1j * self.imag.type(torch.complex64)

def apply_complex(fr, fi, input, dtype=torch.complex64, CR_mode=False):
    """Multiplication like operation"""
    input = Complex_Real(input[..., 0], input[..., 0])
    op = Complex_Real((fr(input.real) - fi(input.imag)), \
                          (fr(input.imag) + fi(input.real)))
    return op

def complex_mul(A, B, CR_mode=False, default=False):
    '''
        Performs the matrix product between two complex matricess
    '''
    if CR_mode:
        A = Complex_Real(A.real, A.imag)
        B = Complex_Real(B.real, B.imag)

    outp_real = torch.mul(A.real, B.real) - torch.mul(A.imag, B.imag)
    outp_imag = torch.mul(A.real, B.imag) + torch.mul(A.imag, B.real)

    if CR_mode:
        return Complex_Real(outp_real, outp_imag)
    elif default:
        print("Warning: Default operation for sanity check ---> Works good")
        return torch.mul(A, B)
    else:
        return outp_real.type(torch.complex64) + 1j * outp_imag.type(torch.complex64)

def complex_div(A, B, CR_mode=False, default=False):
    '''
        Performs the matrix product between two complex matricess
    '''
    if CR_mode:
        A = Complex_Real(A.real, A.imag)
        B = Complex_Real(B.real, B.imag)
        B_inv = complex_inv(B, CR_mode=True)
        outp = complex_mul(A, B_inv, CR_mode=True)
        return outp
    elif default:  # THis not working
        print("Warning: Default operation for sanity check ---> DO NOT WORK")
        return torch.div(A, B)
    else:
        B_inv = complex_inv(B, CR_mode=False)
        outp = complex_mul(A, B_inv, CR_mode=False)
        return outp

def complex_abs_sqr(A, CR_mode=False, default=False):
    if CR_mode:
        A = Complex_Real(A.real, A.imag)
        output = complex_mul(A, A.conj(), CR_mode=True)
        output = output.real
    elif default:
        print("Warning: Default operation for sanity check ---> DO NOT WORK")
        return torch.abs(A)**2  # Not working
    else:
        output = complex_mul(A, A.conj(), CR_mode=False)
        output = output.real
    return output

def complex_inv(A, CR_mode=False, default=False):
    if CR_mode:
        A = Complex_Real(A.real, A.imag)
        denom = complex_abs_sqr(A, CR_mode=True)
    else:
        denom = complex_abs_sqr(A, CR_mode=False)
    outp_real = torch.div(A.real, denom)
    outp_imag = torch.div(-A.imag, denom)
    if CR_mode:
        return Complex_Real(outp_real, outp_imag)
    elif default:
        print("Warning: Default operation for sanity check ---> ---> Works good")
        return torch.div(1, A)
    else:
        return outp_real + 1j * outp_imag # torch.div(1, A)

def complex_avg_pool2d(input, CR_mode=False, *args, **kwargs):
    '''
    Perform complex average pooling.
    '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    absolute_value_real = avg_pool2d(input.real, *args, **kwargs)
    absolute_value_imag = avg_pool2d(input.imag, *args, **kwargs)
    if CR_mode:
        return Complex_Real(absolute_value_real, absolute_value_imag)
    else:
        return absolute_value_real.type(torch.complex64) + 1j * absolute_value_imag.type(torch.complex64)

def complex_normalize(input, CR_mode=False):
    '''
    Perform complex normalization
    '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    real_value, imag_value = input.real, input.imag
    real_norm = (real_value - real_value.mean()) / real_value.std()
    imag_norm = (imag_value - imag_value.mean()) / imag_value.std()

    if CR_mode:
        return Complex_Real(real_norm, imag_norm)
    else:
        return real_norm.type(torch.complex64) + 1j * imag_norm.type(torch.complex64)

def complex_relu(input, CR_mode=False):
    if CR_mode:
        input = Complex_Real(input.real, input.imag)
        return Complex_Real(relu(input.real), relu(input.imag))
    else:
        return relu(input.real).type(torch.complex64) + 1j * relu(input.imag).type(torch.complex64)

def complex_Crelu(input, CR_mode=False):
    '''
       Guberman ReLU:
       Nitzan Guberman. On complex valued convolutional neural networks. arXiv preprint arXiv:1602.09046, 2016
       Eq.(5)
       https://arxiv.org/pdf/1705.09792.pdf
       '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    phase = input.angle()
    # Check whether phase <= pi/2
    le = torch.le(phase, np.pi / 2)
    # if phase <= pi/2, keep it in comp
    # if phase > pi/2, throw it away and set comp equal to 0
    # Check whether phase >= 0
    y = torch.zeros_like(input.real)
    x_r = torch.where(le, input.real, y)
    x_i = torch.where(le, input.imag, y)
    # if phase >= 0, keep it
    # if phase < 0, throw it away and set output equal to 0
    ge = torch.ge(phase, 0)
    op_r = torch.where(ge, x_r, y)
    op_i = torch.where(ge, x_i, y)

    if CR_mode:
        op_ons = Complex_Real(op_r, op_i)
    else:
        op_ons = op_r + 1j * op_i
    return op_ons

# >>>>>>> octaveguinebretiere-master
def complex_sigmoid(input, CR_mode=False):
    if CR_mode:
        input = Complex_Real(input.real, input.imag)
        return Complex_Real(sigmoid(input.real), sigmoid(input.imag))
    else:
        return sigmoid(input.real).type(torch.complex64) + 1j * sigmoid(input.imag).type(torch.complex64)

def complex_tanh(input, CR_mode=False):
    if CR_mode:
        input = Complex_Real(input.real, input.imag)
        return Complex_Real(tanh(input.real), tanh(input.imag))
    else:
        return tanh(input.real).type(torch.complex64) + 1j * tanh(input.imag).type(torch.complex64)

def complex_opposite(input, CR_mode=False):
    if CR_mode:
        input = Complex_Real(input.real, input.imag)
        return Complex_Real(-(input.real), -(input.imag))
    else:
        return -(input.real).type(torch.complex64) + 1j * (-(input.imag).type(torch.complex64))

def complex_stack(input, dim, CR_mode=False):
    if CR_mode:
        input = Complex_Real(input.real, input.imag)
    input_real = [x.real for x in input]
    input_imag = [x.imag for x in input]
    if CR_mode:
        return Complex_Real(torch.stack(input_real, dim), torch.stack(input_imag, dim))
    else:
        return torch.stack(input_real, dim).type(torch.complex64) + 1j * torch.stack(input_imag, dim).type(
            torch.complex64)

def _retrieve_elements_from_indices(tensor, indices):  # Tensor: Batch X Ch X M X N
    flattened_tensor = tensor.flatten(start_dim=-2)
    output = flattened_tensor.gather(dim=-1, index=indices.flatten(start_dim=-2)).view_as(indices)
    return output

def _retrieve_elements_from_indices1D(tensor, indices):  # Tensor: Batch X Ch X M
    flattened_tensor = tensor.flatten(start_dim=-1)
    output = flattened_tensor.gather(dim=-1, index=indices.flatten(start_dim=-1)).view_as(indices)
    return output

def complex_upsampleRI(input, size=None, scale_factor=None, CR_mode=False, mode='nearest',
                       align_corners=None, recompute_scale_factor=None):
    '''
        Performs upsampling by separately interpolating the real and imaginary part and recombining
    '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    outp_real = interpolate(input.real, size=size, scale_factor=scale_factor, mode=mode,
                            align_corners=align_corners, recompute_scale_factor=recompute_scale_factor)
    outp_imag = interpolate(input.imag, size=size, scale_factor=scale_factor, mode=mode,
                            align_corners=align_corners, recompute_scale_factor=recompute_scale_factor)
    if CR_mode:
        return Complex_Real(outp_real, outp_imag)
    else:
        return outp_real.type(torch.complex64) + 1j * outp_imag.type(torch.complex64)

def complex_upsampleMP(input, size=None, scale_factor=None, CR_mode=False, mode='nearest',
                       align_corners=None, recompute_scale_factor=None):
    '''
        Performs upsampling by separately interpolating the amplitude and phase part and recombining
    '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    outp_abs = interpolate(input.abs(), size=size, scale_factor=scale_factor, mode=mode,
                           align_corners=align_corners, recompute_scale_factor=recompute_scale_factor)
    angle = torch.atan2(input.imag, input.real)
    outp_angle = interpolate(angle, size=size, scale_factor=scale_factor, mode=mode,
                             align_corners=align_corners, recompute_scale_factor=recompute_scale_factor)
    if CR_mode:
        return Complex_Real(outp_abs * torch.cos(angle), outp_abs * torch.sin(angle))
    else:
        return outp_abs \
               * (torch.cos(angle).type(torch.complex64) + 1j * torch.sin(angle).type(torch.complex64))

def complex_max_pool2d(input, kernel_size, stride=None, padding=0, CR_mode=False,
                       dilation=1, ceil_mode=False, return_indices=False):
    '''
    Perform complex max pooling by selecting on the absolute value on the complex values.
    '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    assert input.real.dim() == 4, 'Dimension 4 is allowed for maxpool2D (2D CNN)'
    # assert number > 0, f"number greater than 0 expected, got: {number}"

    absolute_value, indices = max_pool2d(
        input.abs(),
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
        return_indices=True
    )
    output_real = _retrieve_elements_from_indices(input.real, indices)
    output_imag = _retrieve_elements_from_indices(input.imag, indices)
    if CR_mode:
        return Complex_Real(output_real, output_imag)
    else:
        return output_real.type(torch.complex64) + 1j * output_imag.type(torch.complex64)


def complex_max_pool1d(input, kernel_size, stride=None, padding=0, CR_mode=False,
                       dilation=1, ceil_mode=False, return_indices=False):
    '''
    Perform complex max pooling by selecting on the absolute value on the complex values.
    '''
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    assert input.real.dim() == 3, 'Dimension 3 is allowed for maxpool1D (1D CNN)'

    absolute_value, indices = max_pool1d(
        input.abs(),
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
        return_indices=True
    )
    output_real = _retrieve_elements_from_indices1D(input.real, indices)  # Todo: Ensure this is 1D
    output_imag = _retrieve_elements_from_indices1D(input.imag, indices)

    if CR_mode:
        return Complex_Real(output_real, output_imag)
    else:
        return output_real.type(torch.complex64) + 1j * output_imag.type(torch.complex64)

def complex_dropout(input, p=0.5, training=True, CR_mode=False):
    """Have an additional scaling (considering each complex number as two numbers)"""
    # need to have the same dropout mask for real and imaginary part,
    # this not a clean solution!
    # mask = torch.ones_like(input).type(torch.float32)
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    mask = torch.ones_like(input.real, dtype=torch.float32)
    mask = dropout(mask, p, training)
    if CR_mode:
        mask = Complex_Real(mask, torch.zeros_like(mask))
        return complex_mul(mask, input, CR_mode)
    else:
        mask.type(input.dtype)
        return torch.mul(mask, input)

def complex_dropout2d(input, p=0.5, training=True, CR_mode=False):
    """Have an additional scaling (considering each complex number as two numbers)"""
    # need to have the same dropout mask for real and imaginary part,
    # this not a clean solution!
    if CR_mode:
        input = Complex_Real(input.real, input.imag)

    mask = torch.ones(*input.real.shape, dtype=torch.float32)
    mask = dropout2d(mask, p, training)
    if CR_mode:
        mask = Complex_Real(mask, torch.zeros_like(mask))
        return complex_mul(mask, input, CR_mode)
    else:
        mask.type(input.dtype)
        return torch.mul(mask, input)

# Our function
def complex_flatten(input, start_dim=1, end_dim=-1, CR_mode=False):
    if CR_mode:
        input = Complex_Real(input.real, input.imag)
        flattened_tensor = Complex_Real(torch.flatten(input.real, start_dim, end_dim), \
                                        torch.flatten(input.imag, start_dim, end_dim))
    else:
        flattened_tensor = torch.flatten(input.real, start_dim, end_dim).type(torch.complex64) + \
                           + 1j * torch.flatten(input.imag, start_dim, end_dim).type(torch.complex64)
    return flattened_tensor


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

    if 0: # Checking abs()
        seed_torch_here()
        input = torch.randn(30, 30) + 1j * torch.randn(30, 30)
        input_complex = Complex_Real(input.real, input.imag)
        input2 = torch.randn(30, 30) + 1j * torch.randn(30, 30)
        input_complex2 = Complex_Real(input2.real, input2.imag)

        b1 = input.abs()
        b2 = input_complex.abs()
        print("Absolute")
        compare_tensors(b1, b2)

        b1 = input.conj()
        b2 = input_complex.conj()
        print("Conjugate")
        compare_tensors(b1, b2.as_complex())

        # Mul
        op = complex_mul(input_complex, input_complex2, CR_mode=True)
        op2 = complex_mul(input, input2, CR_mode=False)
        op3 = complex_mul(input, input2, default=True)
        print("Multiply (w/ Custom)")
        compare_tensors(op2, op.as_complex())
        print("Multiply (w/default))")
        compare_tensors(op3, op.as_complex())
        # print(op3)

        # # Checking absoute in torch
        # op2 = complex_mul(input, input.conj(), CR_mode=False)
        # op3 = complex_mul(input, input.conj(), default=True)
        # print("Abs sqr:Mul input anf ")
        # compare_tensors(op2, op3)
        # print("Abs sqr: Custom way")
        # op4 = input.abs()**2
        # compare_tensors(op3.real, op4)

        # Check abs square
        op = complex_abs_sqr(input, CR_mode=False)
        op2 = complex_abs_sqr(input, CR_mode=True)
        print("Custom Abs sqr")
        compare_tensors(op, op2)
        op3 = complex_abs_sqr(input, default=True)
        print("Default Abs square")
        compare_tensors(op3, op2)

        # Checking Complex invers
        op = complex_inv(input, CR_mode=False)
        op2 = complex_inv(input, CR_mode=True)
        print("Custom Inverse")
        compare_tensors(op, op2.as_complex())
        op3 = complex_inv(input, default=True)
        print("Default Inverse")
        compare_tensors(op3, op2.as_complex())

        # Checking Complex divide
        op = complex_div(input_complex, input_complex2, CR_mode=True)
        # op2 = complex_div(input, input2, CR_mode=False)
        op3 = complex_div(input, input2, default=True)
        print("Divide (w/ Custom)")
        # compare_tensors(op2, op.as_complex())
        print("Divide (w/default))")
        compare_tensors(op3, op.as_complex())

        # Complex divide by complex mul
        # Checking Complex invers
        # op = complex_inv(input2, CR_mode=False)
        op2 = complex_inv(input2, CR_mode=True)
        # print("Custom Inverse")
        # compare_tensors(op, op2.as_complex())
        op3 = complex_inv(input2, default=True)
        print("Compare Default Inverse")
        compare_tensors(op3, op2.as_complex())
        # Mult starts
        op_mul = complex_mul(input, op2, CR_mode=True)
        # op2_mul = complex_mul(input, op, CR_mode=False)
        print("Compare Default Divide (via inverse)")
        op3_mul = complex_mul(input, op3, default=True)
        compare_tensors(op3_mul, op_mul.as_complex())

        # b1 = complex_inv(input)
        # b2 = complex_inv(input, CR_mode=True)
        # print(b1, b2.as_complex())
        # compare_tensors(b1, b2.as_complex())
    if 1:
        inspect_gradient = True
        seed_flag = True
        seed_now = 13
        seed_torch_here(seed_flag, seed_now)
        init0_state = torch.random.get_rng_state()
        # Case: Inhernet Complex
        CR_mode = False
        input = torch.randn(10, 20, 400, 400) + 1j * torch.randn(10, 20, 400, 400)
        # input = torch.randn(10, 20, 400) + 1j * torch.randn(10, 20, 400)  # 1D CNN
        # seed_torch_here(seed_flag, seed_now)
        init_state = torch.get_rng_state()
        # print(torch.equal(init0_state, init_state))



        input.requires_grad_(requires_grad=True)
        # Layer
        output = input
        avgpool2d_flag = True
        zrelu_flag = True
        crelu_flag = True
        dropout_flag = True
        dropout2d_flag = True
        maxpool2d_flag = True
        maxpool1d_flag = False
        flatten_flag = True

        if avgpool2d_flag:  # Average pool 2d
            output = complex_avg_pool2d(output, kernel_size=2, CR_mode=CR_mode)
            print('Layer: Avg_pool2D')
        if zrelu_flag:  # ZReLU
            output = complex_relu(output, CR_mode=CR_mode)
            print('Layer: ZReLU')
        if crelu_flag:  # CReLU
            output = complex_Crelu(output, CR_mode=CR_mode)
            print('Layer: CReLU')
        if dropout_flag:  # Dropout
            output = complex_dropout(output, CR_mode=CR_mode)
            print('Layer: Dropout')
        if dropout2d_flag:  # Dropout 2d
            output = complex_dropout2d(output, CR_mode=CR_mode)
            print('Layer: Dropout 2d')
        if maxpool2d_flag:  # Maxpool2d
            output = complex_max_pool2d(output, 2, CR_mode=CR_mode)
            print('Layer: Maxpool2d')
        if maxpool1d_flag:  # Maxpool1d
            output = complex_max_pool1d(output, 2, CR_mode=CR_mode)
            print('Layer: Maxpool1d')
        if flatten_flag:  # Flatten
            output = complex_flatten(output, CR_mode=CR_mode)
            print('Layer: Flattening')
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

        ip_real = input.detach().clone().real
        ip_imag = input.detach().clone().imag
        # ip_real = ip_real.numpy()
        # ip_imag = ip_imag.numpy()
        input2 = Complex_Real(input.detach().clone().real, input.detach().clone().imag) # Not working for dropout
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
        if avgpool2d_flag:  # Average pool 2d
            output2 = complex_avg_pool2d(output2, kernel_size=2, CR_mode=CR_mode)
            print('CR:Layer: Avg_pool2D')
        if zrelu_flag:  # CReLU
            output2 = complex_relu(output2, CR_mode=CR_mode)
            print('CR:Layer: ReLU')
        if crelu_flag:  # CReLU
            output2 = complex_Crelu(output2, CR_mode=CR_mode)
            print('CR: Layer: CReLU')
        if dropout_flag:  # Dropout
            output2 = complex_dropout(output2, CR_mode=CR_mode)
            print('CR: Layer: Dropout')
        if dropout2d_flag:  # Dropout2d
            output2 = complex_dropout2d(output2, CR_mode=CR_mode)
            print('CR: Layer: Dropout 2d')
        if maxpool2d_flag:  # Maxpool2d
            output2 = complex_max_pool2d(output2, 2, CR_mode=CR_mode)
            print('CR: Layer: Maxpool2d')
        if maxpool1d_flag:  # Maxpool1d
            output2 = complex_max_pool1d(output2, 2, CR_mode=CR_mode)
            print('CR: Layer: Maxpool1d')
        if flatten_flag:  # Flatten
            output2 = complex_flatten(output2, CR_mode=CR_mode)
            print('CR: Layer: Flattening')
        # print(input_custom.as_complex(), output2.as_complex())
        # Gradient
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
        # print("input.grad :", dx2)
        # print("Output comparison")
        # print('Equiv', torch.eq(output, output2))
        # print('Close', torch.isclose(output, output2))
        # print('Hi')
        # print('Gradients comparison')
        # # print(dx)
        # # print(dx2)
        # print('Equiv', torch.eq(dx, dx2))
        # print('Close', torch.isclose(dx, dx2))

    if 0:  # Understanding network graphs
        if 0:  # Clone, detach, and deep copy
            zero_grad_req = True
            x = torch.ones(5, requires_grad=True)
            output1 = x * 1
            # x = x*2   # Once did some operation, do not change that variable
            y = x.clone()
            z = x.clone()
            m = x.detach().clone()
            output2 = y * 2
            output3 = z * 3
            output4 = m * 4
            output1.backward(torch.ones_like(output1), retain_graph=True)
            print(x.grad, 'Grad of Output1')
            if zero_grad_req:
                zero_grad(x)
            output2.backward(torch.ones_like(output2), retain_graph=True)
            print(x.grad, 'Grad of Output2')
            if zero_grad_req:
                zero_grad(x)
            output3.backward(torch.ones_like(output3), retain_graph=True)
            print(x.grad, 'Grad of Output3')
            if zero_grad_req:
                zero_grad(x)
            try:
                output4.backward(torch.ones_like(output4), retain_graph=True)
                print(x.grad, 'Grad of Output4')
            except Exception:
                traceback.print_exc()
            if zero_grad_req:
                zero_grad(x)
            sum = output1 + output2 + output3 + output4
            sum.backward(torch.ones_like(sum))
            print(x.grad, 'Grad of Sum')
            print(sum, 'Output')


        if 1:  # Clone, detach, and deep copy gradients
            x = torch.ones(5)
            x.requires_grad_(requires_grad=True)
            print(x.data_ptr(), 'Leaf X', x.requires_grad, x)
            x = x*2
            x.retain_grad()

            # print(id(x))
            print(x.data_ptr())
            # print(id(x))
            z = x
            y = x.detach()
            m = x.clone()

            print(z.data_ptr(), '= X', z.requires_grad, z)
            print(y.data_ptr(), 'Detach X', y.requires_grad, y)
            print(m.data_ptr(), 'Clone X', m.requires_grad, m)

            inplace_mode = False

            print('Inplace', inplace_mode)
            if inplace_mode:
                x *= 2
                # x *= 4

            else:
                x = x * 2
                x.retain_grad()
            # print(id(z))
            print(z.data_ptr(), '= X', z.requires_grad, z)
            print(y.data_ptr(), 'Detach X', y.requires_grad, y)
            print(m.data_ptr(), 'Clone X', m.requires_grad, m)
            print(x.data_ptr(), 'New X', x.requires_grad, x)

            output = 2 * m + 2 * y + 2 * z + 2 * x
            output.backward(torch.ones_like(output))
            print(x.grad, 'Grad of Output')
            print(output, 'Output')

    if 0:
        seed_flag = True
        seed_now = 11
        seed_torch_here(seed_flag, seed_now)
        input = torch.randn(1, 2, 4, 4)
        input.requires_grad_(requires_grad=True)
        output = max_pool2d(input, 2)
        output = relu(output)
        output.backward(torch.ones_like(output))
        print(input.grad.clone())

        # Manipulating input without detach clone
        input = input.detach()
        input.requires_grad_(requires_grad=True)
        input2 = input
        output2 = input2 * 2
        try:
            print(input.grad.clone())
        except:
            print("An exception occurred: Input grad not present")
        output2.backward(torch.ones_like(output2))
        print(input.grad.clone())


    if 0:  # Droput consistency
        # Torch Real case
        if 0:
            torch.manual_seed(9999)
            a = dropout(torch.ones(1000))
            torch.manual_seed(9999)
            b = dropout(torch.ones(1000))
            print(sum(abs(a - b)))

            seed_flag = True
            seed_torch_here(seed_flag)
            a = dropout(torch.ones(1000))
            seed_flag = True
            seed_torch_here(seed_flag)
            b = dropout(torch.ones(1000))
            print(sum(abs(a - b)))
        # > tensor(0.)
        # Torch Complex case
        if 1:
            seed_torch_here(True)
            CR_mode = False
            input = torch.randn(1, 2, 4, 4) + 1j * torch.randn(1, 2, 4, 4)
            output = complex_dropout(input, CR_mode=CR_mode)
            seed_torch_here(True)
            CR_mode = True
            input2 = torch.randn(1, 2, 4, 4) + 1j * torch.randn(1, 2, 4, 4)
            if CR_mode:
                input2 = Complex_Real(input2.real, input2.imag)
                print('CR mode')
            output2 = complex_dropout(input2, CR_mode=CR_mode)
            if CR_mode:
                input2 = Complex_Real(input2.real, input2.imag).as_complex()
                output2 = Complex_Real(output2.real, output2.imag).as_complex()
            print("Input comparison")
            compare_tensors(input, input2)
            print("Output comparison")
            compare_tensors(output, output2)

    if 0:  # Checking complex dropout
        print('Real Case')
        input = torch.ones(1, 8, 4, 4)
        input.requires_grad_(requires_grad=True)
        drop = dropout(input, p=0.5)
        drop2d = dropout2d(input, p=0.5)
        print(drop, drop2d)
        print('Real Case Mean', 'Input:', input.mean(), 'Dropout:', drop.mean(), 'Dropout2d:', drop2d.mean())
        # Gradient
        print('Gradients')
        drop.backward(torch.ones_like(drop))
        dx = input.grad.clone()
        print(dx)

        #
        # print('Old Complex Case')
        # input_cx = torch.ones(1, 8, 4, 4) + 1j * torch.ones(1, 8, 4, 4)
        # input_cx.requires_grad_(requires_grad=True)
        # drop_complex = complex_dropout_old(input_cx, p=0.5)
        # drop2d_complex = complex_dropout2d_old(input_cx, p=0.5)
        # print(drop_complex, drop2d_complex)
        # print('Complex Case Mean', 'Input:', input_cx.mean(), 'Dropout:', drop_complex.mean(), 'Dropout2d:', drop2d_complex.mean())
        # # Gradients
        # print('Gradients')
        # drop_complex.backward(torch.ones_like(drop_complex.real))
        # dx_cx = input_cx.grad.clone()
        # print(dx_cx)

        print('New Complex Case')
        input_cx_2 = torch.ones(1, 8, 4, 4) + 1j * torch.ones(1, 8, 4, 4)
        input_cx_2.requires_grad_(requires_grad=True)
        drop_complex_2 = complex_dropout(input_cx_2, p=0.5)
        drop2d_complex_2 = complex_dropout2d(input_cx_2, p=0.5)
        print(drop_complex_2, drop2d_complex_2)
        print('Complex Case Mean', 'Input:', input_cx_2.mean(), 'Dropout:', drop_complex_2.mean(), 'Dropout2d:',
              drop2d_complex_2.mean())
        # Gradients
        print('Gradients')
        CR_mode = False
        output_2 = drop_complex_2
        # output_2 = complex_relu(output_2, CR_mode=CR_mode)
        # output_2 = torch.sqrt(
        #     torch.mul(drop_complex_2.conj(), drop_complex_2).real + 1e-10) # epsilon is very important
        output_2.backward(torch.ones_like(output_2))
        dx_cx_2 = input_cx_2.grad.clone()
        print(dx_cx_2)
        a = 2

    if 0:  # Comparing the torch.mul and complex_mul
        # Case: Inhernet Complex
        CR_mode = False
        input = torch.randn(1, 8, 4) + 1j * torch.randn(1, 8, 4)
        input = input.requires_grad_(requires_grad=True)
        # Layer
        output = input
        output_demo = input
        # Gradient
        output = torch.sqrt(
            torch.mul(output.conj(), output).real)
        output_demo = torch.sqrt(
            complex_mul(output_demo.conj(), output_demo, CR_mode=CR_mode).real)
        print('Equiv', torch.eq(output, output_demo))
        output.backward(torch.ones_like(output))
        dx = input.grad.clone()
        # print("input.grad :", dx)
        # Zeroing gradient
        zero_grad(input)
        output_demo.backward(torch.ones_like(output_demo))
        dx_demo = input.grad.clone()
        # print("input.grad :", dx_demo)
        print('Equivfsd', torch.equal(dx, dx_demo))
    if 0:  # Setting gradients for both
        # Real class
        input_inherent = torch.randn(1, 4, 4) + 1j * torch.randn(1, 4, 4)
        print(input_inherent.requires_grad)
        input_inherent.requires_grad_(requires_grad=True)
        print(input_inherent.requires_grad)
        print(input_inherent.grad)
        # complex class
        print('Started Complex class')
        input_inherent2 = torch.randn(1, 4, 4) + 1j * torch.randn(1, 4, 4)
        input_custom = Complex_Real(input_inherent2.real, input_inherent2.imag)
        print(input_custom.real.requires_grad, input_custom.imag.requires_grad)
        print(input_custom.requires_grad)
        input_custom.requires_grad_(requires_grad=True)
        print(input_custom.imag.requires_grad, input_custom.real.requires_grad)
        print(input_custom.requires_grad)
        print(input_custom.real.grad, input_custom.imag.grad)
        a = 2

    if 0:  # Comparing inherent complex and custom complex: (small scale)
        input_inherent = torch.randn(1, 4, 4) + 1j * torch.randn(1, 4, 4)
        input_custom = Complex_Real(input_inherent.real, input_inherent.imag)
        # If change somthing the rest will be changed
        print(torch.eq(input_inherent, input_custom.as_complex()))
        input_inherent.real.mul_(2)
        input_custom.real.mul_(2)
        print(torch.eq(input_inherent, input_custom.as_complex()))
        # Chain applying the function
        print('Chain application',
              torch.eq(input_inherent, Complex_Real(input_custom.real, input_custom.imag).as_complex()))
        input_custom = Complex_Real(input_custom.real, input_custom.imag)

        print('Equiv Real', torch.eq(input_inherent.real, input_custom.real))
        print('Equiv Imag', torch.eq(input_inherent.imag, input_custom.imag))
        print('Equiv Abs', torch.eq(input_inherent.abs(), input_custom.abs()))
        print('Equiv Phase', torch.eq(input_inherent.angle(), input_custom.angle()))

    if 0:  # Comparing inherent complex and custom complex: (Large scale)
        input_inherent = torch.randn(40, 400, 400) + 1j * torch.randn(40, 400, 400)
        input_custom = Complex_Real(input_inherent.real, input_inherent.imag)
        input_custom = Complex_Real(input_custom.real, input_custom.imag)  # Chain application
        input_custom = Complex_Real(input_custom.real, input_custom.imag)  # Chain application
        print("Real parts comparison")
        compare_tensors(input_inherent.real, input_custom.real)
        print("Imaginary parts comparison")
        compare_tensors(input_inherent.imag, input_custom.imag)
        print("Absolute parts comparison")
        compare_tensors(input_inherent.abs(), input_custom.abs())
        print("Phase parts comparison")
        compare_tensors(input_inherent.angle(), input_custom.angle())

    if 0:  # Comparing maxpool 1D old and new
        # -------- Complex max-pool 1D "Old"
        input = torch.randn(1, 8, 4) + 1j * torch.randn(1, 8, 4)
        input = input.requires_grad_(requires_grad=True)
        # Output
        output = complex_max_pool2d(input, 2)
        print(input, input.abs(), output)
        # Gradient
        output = torch.sqrt(
            torch.mul(torch.conj(output), output).real)
        output.backward(torch.ones_like(output))
        dx = input.grad.clone()
        print("input.grad :", dx)
        # Zeroing gradient
        zero_grad(input)
        # -------- Complex max-pool 1D "New"
        dx_init = input.grad.clone()
        print("Initial input.grad :", dx_init)
        output2 = complex_max_transf_pool2d(input, 2)
        print(input, input.abs(), output2)
        # Gradient
        output2 = torch.sqrt(
            torch.mul(torch.conj(output2), output2).real)
        output2.backward(torch.ones_like(output2))
        dx2 = input.grad.clone()
        print("input.grad :", dx2)
        print("Output comparison")
        print('Equiv', torch.eq(output, output2))
        print('Close', torch.isclose(output, output2))
        print('Hi')
        print('Gradients comparison')
        print(dx)
        print(dx2)
        print(torch.eq(dx, dx2))
        print(torch.isclose(dx, dx2))
