"""Build the loss and the optimizer from their names in the parameters file"""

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
