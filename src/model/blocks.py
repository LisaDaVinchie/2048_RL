"""Neural networks blocks"""

from typing import Tuple

import torch as th
from torch import nn

class ConvBlock(nn.Module):
    """Convolutional block composed of 4 convolutions in serie"""

    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            kernel_sizes: Tuple[int, int, int, int] = None
        ):
        super().__init__()
        d = output_dim // 4
        self.conv1 = nn.Conv2d(input_dim, d, kernel_sizes[0], padding='same')
        self.conv2 = nn.Conv2d(input_dim, d, kernel_sizes[1], padding='same')
        self.conv3 = nn.Conv2d(input_dim, d, kernel_sizes[2], padding='same')
        self.conv4 = nn.Conv2d(input_dim, d, kernel_sizes[3], padding='same')

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Forward pass of the convolutional block

        Args:
            x (th.Tensor): tensor of shape (B, C, H, W)

        Returns:
            th.Tensor: concatenated convolution results, shape (B, 3 x C, H, W)
        """

        return th.cat((self.conv1(x), self.conv2(x), self.conv3(x), self.conv4(x)), dim=1)
