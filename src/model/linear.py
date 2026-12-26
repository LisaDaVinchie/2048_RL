"""Fully connected model"""

import torch as th
from torch import nn

from .base import BaseModel


class LinearModel(BaseModel):
    """Three hidden dense layers, whose sizes are the `middle_channels`"""

    config_section = "Linear_model"
    default_middle_channels = (16, 32, 64)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        input_size = self.in_channels * self.grid_size * self.grid_size

        self.fc1 = nn.Linear(input_size, self.middle_channels[0])
        self.fc2 = nn.Linear(self.middle_channels[0], self.middle_channels[1])
        self.fc3 = nn.Linear(self.middle_channels[1], self.middle_channels[2])
        self.fc4 = nn.Linear(self.middle_channels[2], self.action_size)

        self.activation = nn.ReLU()

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = x.reshape(x.size(0), -1)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.activation(self.fc3(x))
        return self.fc4(x)
