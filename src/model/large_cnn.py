"""Convolutional model with parallel kernels of different sizes"""

from pathlib import Path
from typing import Sequence

import torch as th
from torch import nn
from torch.nn import functional as F

from .base import BaseModel
from .blocks import ConcatenatedConvBlock


class LargeCNN(BaseModel):
    """Concatenated convolutional blocks followed by two dense layers.

    `middle_channels` holds the output channels of each block, then the size of
    the hidden dense layer. The output channels of each block must be divisible
    by the number of kernels, as every block uses all the `kernel_sizes` in parallel.
    The blocks are named conv1, conv2, ...
    """

    config_section = "Large_CNN"
    default_middle_channels = (12, 12, 12, 12)
    min_middle_channels = 2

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

        *conv_channels, hidden_size = self.middle_channels
        channels = [self.in_channels, *conv_channels]
        self.n_blocks = len(conv_channels)

        for i in range(self.n_blocks):
            self.add_module(
                f"conv{i + 1}",
                ConcatenatedConvBlock(channels[i], channels[i + 1], self.kernel_sizes)
            )

        self.dense1 = nn.Linear(channels[-1] * self.grid_size * self.grid_size, hidden_size)
        self.dropout = nn.Dropout()
        self.dense2 = nn.Linear(hidden_size, self.action_size)

    def forward(self, x: th.Tensor) -> th.Tensor:
        for i in range(1, self.n_blocks + 1):
            x = F.relu(self.get_submodule(f"conv{i}")(x))
        x = th.flatten(x, start_dim=1)
        # Unlike F.dropout, the module is switched off by model.eval()
        x = self.dropout(self.dense1(x))
        return self.dense2(x)
