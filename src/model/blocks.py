"""Neural networks blocks"""

from typing import Sequence

import torch as th
from torch import nn

class ConcatenatedConvBlock(nn.Module):
    """Convolutions with different kernel sizes, applied in parallel and concatenated"""

    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            kernel_sizes: Sequence[int]
        ):
        super().__init__()

        if output_dim % len(kernel_sizes) != 0:
            raise ValueError(
                f"The output dimension ({output_dim}) must be divisible by "
                f"the number of kernels ({len(kernel_sizes)})"
            )

        d = output_dim // len(kernel_sizes)

        # A ModuleList, not a list: the parameters must be registered to be trained and saved
        self.convs = nn.ModuleList(
            nn.Conv2d(input_dim, d, k, padding='same') for k in kernel_sizes
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Forward pass of the convolutional block

        Args:
            x (th.Tensor): tensor of shape (B, C, H, W)

        Returns:
            th.Tensor: concatenated convolution results, shape (B, output_dim, H, W)
        """

        return th.cat([conv(x) for conv in self.convs], dim=1)

class ConvBlock(nn.Module):
    """Stack of layers, each composed of Convolution, optional Batch Normalization and ReLU.

    There is one layer per kernel size. The layers are named conv1, bn1, conv2, bn2, ...
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
            self,
            in_channels: int,
            middle_channels: Sequence[int],
            out_channels: int,
            kernel_sizes: Sequence[int],
            strides: Sequence[int],
            paddings: Sequence[int],
            batchnorm: bool = True
        ):
        super().__init__()

        channels = [in_channels, *middle_channels, out_channels]
        self.n_layers = len(channels) - 1

        if not len(kernel_sizes) == len(strides) == len(paddings) == self.n_layers:
            raise ValueError(
                f"Expected {self.n_layers} kernel sizes, strides and paddings, got "
                f"{len(kernel_sizes)}, {len(strides)} and {len(paddings)}"
            )

        self.batchnorm = batchnorm
        self.activation = nn.ReLU()

        for i in range(self.n_layers):
            self.add_module(f"conv{i + 1}", nn.Conv2d(
                in_channels  = channels[i],
                out_channels = channels[i + 1],
                kernel_size  = kernel_sizes[i],
                stride       = strides[i],
                padding      = paddings[i]
            ))
            if batchnorm:
                self.add_module(f"bn{i + 1}", nn.BatchNorm2d(channels[i + 1]))

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Forward pass of the convolutional block

        Args:
            x (th.Tensor): tensor of shape (B, in_channels, H, W)

        Returns:
            th.Tensor: result of the last layer, shape (B, out_channels, H', W')
        """

        for i in range(1, self.n_layers + 1):
            x = self.get_submodule(f"conv{i}")(x)
            if self.batchnorm:
                x = self.get_submodule(f"bn{i}")(x)
            x = self.activation(x)

        return x
