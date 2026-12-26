"""Base class shared by all the models"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import torch as th
from torch import nn

from utils.import_params_json import load_config


class BaseModel(nn.Module, ABC):
    """The base model class, acting as a contract between the backend and the training pipeline.

    Subclasses name the section of the parameters file they are configured by
    in `config_section`, and implement `forward`. An argument left to None is
    read from the parameters file, then from the defaults.
    """

    config_section: str
    default_middle_channels: Sequence[int]
    # Fewest `middle_channels` the model can be built with
    min_middle_channels: int = 1

    # The arguments are the ones the parameters file can also provide
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        params_path: Path,
        grid_size: int = None,
        action_size: int = None,
        n_channels: int = None,
        middle_channels: Sequence[int] = None,
        representation_kind: str = None
    ):
        super().__init__()

        config = load_config(params_path)
        agent_params = config.get("agent", {})
        training_params = config.get("training", {})
        self._model_params = config.get(self.config_section, {})

        self.grid_size = self._resolve(grid_size, agent_params, "grid_size", 4)
        self.action_size = self._resolve(action_size, agent_params, "action_size", 4)
        self.n_channels = self._resolve(n_channels, agent_params, "n_channels", 11)
        self.representation_kind = self._resolve(
            representation_kind, training_params, "representation_kind", "log2"
        )
        self.middle_channels = self._resolve(
            middle_channels, self._model_params, "middle_channels", self.default_middle_channels
        )

        if len(self.middle_channels) < self.min_middle_channels:
            raise ValueError(
                f"{type(self).__name__} needs at least {self.min_middle_channels} "
                f"middle channels, got {len(self.middle_channels)}"
            )

        # Only the one hot encoding has more than one channel
        self.in_channels = self.n_channels if self.representation_kind == "one_hot" else 1

    @staticmethod
    def _resolve(value: Any, params: dict, name: str, default: Any) -> Any:
        """Return the explicit value if given, else the configured one, else the default"""
        return value if value is not None else params.get(name, default)

    @abstractmethod
    def forward(self, x: th.Tensor) -> th.Tensor:
        """Model forward pass

        Args:
            x (th.Tensor): the encoded grids, of shape (B, C, H, W)

        Returns:
            th.Tensor: the Q value of each action, of shape (B, action_size)
        """
