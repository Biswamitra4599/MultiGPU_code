import torch
import torch.nn as nn
import torch.nn.functional as F
from Src.ComplexValuedAutoencoder_Class_Torch import ComplexBatchNorm2d,  ComplexConvTranspose2d, ComplexReLU, ComplexLeakyReLU, Complexavg_pool2d, ComplexUpsample
from torch.nn import Conv2d, ConvTranspose2d

class Complex_DoubleConv_inherent(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None, kernel_size=3, activation="Relu"):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        if activation == "Relu":
            self.double_conv = nn.Sequential(
                Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=True,dtype=torch.complex64),
                ComplexBatchNorm2d(num_features=mid_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
                ComplexReLU(),
                Conv2d(in_channels=mid_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=True, dtype=torch.complex64),
                ComplexBatchNorm2d(num_features=out_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
                ComplexReLU()
            )
        elif activation == "LeakyRelu":
            self.double_conv = nn.Sequential(
                Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=True,dtype=torch.complex64),
                ComplexBatchNorm2d(num_features=mid_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
                ComplexLeakyReLU(),
                Conv2d(in_channels=mid_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=True, dtype=torch.complex64),
                ComplexBatchNorm2d(num_features=out_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
                ComplexLeakyReLU()
            )
        else:
            print("Activation function not defined")

    def forward(self, x):
        return self.double_conv(x)

class Complex_Down_DoubleConv2d_inherent(nn.Module):
    """Downscaling with avgpool then double conv"""

    def __init__(self, in_channels, out_channels, Conv2d_kernel_size=3, Pooling_kernel_size=2):
        super().__init__()
        self.pool_conv = nn.Sequential(
            # Complexmax_pool2d(kernel_size=Pooling_kernel_size, stride=1, padding=0,
            #                   dilation=1, ceil_mode=False, return_indices=False),
            Complexavg_pool2d(kernel_size=Pooling_kernel_size, stride=None, padding=0,
                              dilation=1, return_indices=False, ceil_mode=False,
                              count_include_pad=True, divisor_override=None),
            Complex_DoubleConv_inherent(in_channels, out_channels, mid_channels=None, kernel_size=Conv2d_kernel_size)
        )

    def forward(self, x):
        return self.pool_conv(x)

class Complex_Up_inherent(nn.Module):
    """Upscaling then double Transpose conv and with Skip connection"""

    def __init__(self, in_channels, out_channels, bilinear=True, Conv2d_kernel_size=3, ConvTrans_kernel_size=2):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = ComplexUpsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.Tconv = Complex_DoubleTransposeConv_inherent(in_channels, out_channels, mid_channels=in_channels // 2, kernel_size=Conv2d_kernel_size)
        else:
            self.up = ComplexConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=ConvTrans_kernel_size, stride=2, padding=0,
                                             output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros')
            self.Tconv = Complex_DoubleTransposeConv_inherent(in_channels, out_channels, mid_channels=None, kernel_size=Conv2d_kernel_size)

    def forward(self, x1, x2):
        # print("x1", x1.size())
        # print("x2", x2.size())
        x1 = self.up(x1)
        # print(f"The shape of upsampled input: {x1.shape}")
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        # print("diffX", diffX)
        # print("diffY", diffY)

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # print("x1", x1.size())
        '''
        if you have padding issues, see
        https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        '''
        x = torch.cat([x2, x1], dim=1)
        # print("x", x.size())
        return self.Tconv(x)

class Complex_DoubleTransposeConv_inherent(nn.Module):
    """(Transpose convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None, kernel_size=3):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            ConvTranspose2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=True, dtype=torch.complex64),
            ComplexBatchNorm2d(num_features=mid_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
            ComplexReLU(),
            ConvTranspose2d(in_channels=mid_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=1, dilation=1, groups=1, bias=True, dtype=torch.complex64),
            ComplexBatchNorm2d(num_features=out_channels, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True),
            ComplexReLU()
        )

    def forward(self, x):
        return self.double_conv(x)

class Complex_OutConv_inherent(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1):
        super(Complex_OutConv_inherent, self).__init__()
        self.out = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, dtype=torch.complex64)

    def forward(self, x):
        return self.out(x)