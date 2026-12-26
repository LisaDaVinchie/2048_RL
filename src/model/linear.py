"""Fully connected model"""

import torch as th
from torch import nn

from .base import BaseModel


class LinearModel(BaseModel):
    """One hidden dense layer for each of the `middle_channels`, then the output layer.

    The layers are named fc1, fc2, ...
    """

    config_section = "Linear_model"
    default_middle_channels = (16, 32, 64)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        input_size = self.in_channels * self.grid_size * self.grid_size

        sizes = [input_size, *self.middle_channels, self.action_size]
        self.n_layers = len(sizes) - 1

        for i in range(self.n_layers):
            self.add_module(f"fc{i + 1}", nn.Linear(sizes[i], sizes[i + 1]))

        self.activation = nn.ReLU()

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = x.reshape(x.size(0), -1)
        for i in range(1, self.n_layers):
            x = self.activation(self.get_submodule(f"fc{i}")(x))
        return self.get_submodule(f"fc{self.n_layers}")(x)
