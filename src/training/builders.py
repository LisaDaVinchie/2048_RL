"""Build the loss, the optimizer and the reward scale from their names in the parameters file"""

from math import log2
from typing import Callable

import torch as th

def build_loss(kind: str) -> th.nn.Module:
    """Return the loss function of the given kind"""
    if kind == "mse":
        return th.nn.MSELoss()
    if kind == "huber":
        return th.nn.SmoothL1Loss()

    raise ValueError("Invalid loss kind")

def build_optimizer(
        learning_rate: float, optimizer_kind: str, model: th.nn.Module
    ) -> th.optim.Optimizer:
    """Return an optimizer of the given kind for the parameters of the model"""
    if optimizer_kind == "adam":
        return th.optim.Adam(model.parameters(), lr=learning_rate)
    if optimizer_kind == "sgd":
        return th.optim.SGD(model.parameters(), lr=learning_rate)
    if optimizer_kind == "rmsprop":
        return th.optim.RMSprop(model.parameters(), lr=learning_rate)

    raise ValueError("Invalid optimizer kind")

def build_reward_scale(kind: str) -> Callable[[float], float]:
    """Return the function applied to a reward before the agent learns from it"""
    if kind == "none":
        return lambda reward: reward
    if kind == "log2":
        # The points of a move are never negative, and 0 stays 0
        return lambda reward: log2(1 + reward)

    raise ValueError("Invalid reward scale")
