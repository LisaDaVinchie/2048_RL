"""Convolutional model"""

import re
from pathlib import Path
from typing import Sequence

import torch as th
from torch import nn

from .base import BaseModel
from .blocks import ConvBlock

# Names the convolutional layers had before being grouped in a ConvBlock
_LEGACY_CONV_KEY = re.compile(r"(conv|bn)\d+\.")


class ConvolutionalModel(BaseModel):
    """Convolutional layers followed by two dense ones.

    `middle_channels` holds the output channels of each convolution, then the
    size of the hidden dense layer: it is one element longer than `kernel_sizes`.
    """

    config_section = "CNN_model"
    default_middle_channels = (16, 32, 64, 128)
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
        padding: Sequence[int] = None,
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
            kernel_sizes, self._model_params, "kernel_sizes", (2, 2, 2)
        )
        self.padding = self._resolve(padding, self._model_params, "padding", (1, 1, 1))
        self.strides = [1] * len(self.kernel_sizes)

        final_grid_size = (
            self.grid_size - sum(self.kernel_sizes) + len(self.kernel_sizes) + 2 * sum(self.padding)
        )

        if final_grid_size < 1:
            raise ValueError("The kernel sizes are too large for the grid size")

        *conv_channels, hidden_size = self.middle_channels

        self.conv_block = ConvBlock(
            in_channels     = self.in_channels,
            middle_channels = conv_channels[:-1],
            out_channels    = conv_channels[-1],
            kernel_sizes    = self.kernel_sizes,
            strides         = self.strides,
            paddings        = self.padding
        )
        self.fc1 = nn.Linear(conv_channels[-1] * final_grid_size * final_grid_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, self.action_size)

        self.activation = nn.ReLU()

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.activation(self.fc1(x))
        return self.fc2(x)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept the weights saved when the convolutions were attributes of the model"""
        for key in list(state_dict):
            name = key[len(prefix):]
            if key.startswith(prefix) and _LEGACY_CONV_KEY.match(name):
                state_dict[f"{prefix}conv_block.{name}"] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
