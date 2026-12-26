"""Convolutional model with parallel kernels of different sizes"""

from pathlib import Path
from typing import Sequence

import torch as th
from torch import nn
from torch.nn import functional as F

from .base import BaseModel
from .blocks import ConcatenatedConvBlock


class Large_CNN(BaseModel):  # pylint: disable=invalid-name
    """Three concatenated convolutional blocks followed by two dense layers.

    Each of the first three `middle_channels` must be divisible by the number of kernels.
    """

    config_section = "Large_CNN"
    default_middle_channels = (12, 12, 12, 12)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        params_path: Path,
        grid_size: int = None,
        action_size: int = None,
        n_channels: int = None,
        middle_channels: Sequence[int] = None,
        kernel_sizes: Sequence[int] = None,
        representation_kind: str = None
    ):
        super().__init__(
            params_path         = params_path,
            grid_size           = grid_size,
            action_size         = action_size,
            n_channels          = n_channels,
            middle_channels     = middle_channels,
            representation_kind = representation_kind
        )

        self.kernel_sizes = self._resolve(
            kernel_sizes, self._model_params, "kernel_sizes", (2, 2, 2, 2)
        )

        channels = self.middle_channels
        self.conv1 = ConcatenatedConvBlock(self.in_channels, channels[0], self.kernel_sizes)
        self.conv2 = ConcatenatedConvBlock(channels[0], channels[1], self.kernel_sizes)
        self.conv3 = ConcatenatedConvBlock(channels[1], channels[2], self.kernel_sizes)
        self.dense1 = nn.Linear(channels[2] * self.grid_size * self.grid_size, channels[3])
        self.dropout = nn.Dropout()
        self.dense2 = nn.Linear(channels[3], self.action_size)

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = th.flatten(x, start_dim=1)
        # Unlike F.dropout, the module is switched off by model.eval()
        x = self.dropout(self.dense1(x))
        return self.dense2(x)
