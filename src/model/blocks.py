"""Neural networks blocks"""

from typing import Tuple

import torch as th
from torch import nn

class ConcatenatedConvBlock(nn.Module):
    """Convolutional block composed of 4 convolutions in serie"""

    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            kernel_sizes: Tuple[int, ...] = None
        ):
        super().__init__()

        d = output_dim // len(kernel_sizes)

        self.convs = [nn.Conv2d(input_dim, d, k, padding='same') for k in kernel_sizes]

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Forward pass of the convolutional block

        Args:
            x (th.Tensor): tensor of shape (B, C, H, W)

        Returns:
            th.Tensor: concatenated convolution results, shape (B, C, H, W)
        """

        return th.cat([conv(x) for conv in self.convs], dim=1)

class ConvBlock(nn.Module):
    """Convolutional block composed of Convolution, Pooling and Relu"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int,
            padding: int,
            batchnorm: bool = True
        ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels  = in_channels,
            out_channels = out_channels,
            kernel_size  = kernel_size,
            stride       = stride,
            padding      = padding
        )
        self.bn = nn.BatchNorm2d(out_channels)

        self.activation = nn.ReLU()

        self.batchnorm = batchnorm

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Forward pass of the convolutional block

        Args:
            x (th.Tensor): tensor of shape (B, C, H, W)

        Returns:
            th.Tensor: concatenated convolution results, shape (B, C, H, W)
        """

        conv = self.conv(x)

        if self.batchnorm:
            return self.activation(self.bn(conv))

        return self.activation(conv)
