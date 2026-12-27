"""Policy playing the moves of a trained agent"""

from pathlib import Path
from typing import Callable

import numpy as np

from agent.dqn_agent import DQNAgent
from game.env import Game2048Env
from model.factory import build_model
from utils.import_params_json import read_json
from utils.representations import build_representation

from .base import BasePolicy

class AgentPolicy(BasePolicy):
    """Choose the action with the highest Q value among the ones that change the grid"""

    def __init__(
            self,
            agent: DQNAgent,
            encode_function: Callable[[np.ndarray], np.ndarray],
            valid_actions_function: Callable[[np.ndarray], np.ndarray]
        ):
        self.agent = agent
        self.encode_function = encode_function
        self.valid_actions_function = valid_actions_function
        # Without this, batch normalization and dropout would behave as during the training
        self.agent.model.eval()

    @classmethod
    def from_files(cls, params_path: Path, weights_path: Path) -> "AgentPolicy":
        """Build the agent described by the parameters file and load its weights"""
        config = read_json(params_path)["training"]
        agent = DQNAgent(params_path, build_model(params_path, config["model_kind"]))
        agent.load(weights_path)

        return cls(
            agent,
            build_representation(config["representation_kind"], agent.n_channels),
            Game2048Env(size=agent.grid_size).valid_actions
        )

    def choose_action(self, grid: np.ndarray) -> int:
        action, _ = self.agent.choose_action(
            self.encode_function(grid),
            training=False,
            valid_actions=self.valid_actions_function(grid)
        )
        return int(action)
