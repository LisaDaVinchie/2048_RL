"""Policies: the ways of choosing an action from the grid"""

from typing import Callable

import numpy as np

from agent_class import DQN_Agent

# Choose an action from the grid
Policy = Callable[[np.ndarray], int]

def random_policy(grid: np.ndarray) -> int:  # pylint: disable=unused-argument
    """Choose any of the four actions"""
    return np.random.randint(0, 4)

def agent_policy(
        agent: DQN_Agent, encode_function: Callable[[np.ndarray], np.ndarray]
    ) -> Policy:
    """Choose the action with the highest Q value"""
    # Without this, batch normalization and dropout would behave as during the training
    agent.model.eval()

    return lambda grid: int(agent.choose_action(encode_function(grid), training=False)[0])
