"""Encodings of the grid given to the models"""

from typing import Callable

import numpy as np

def to_one_hot(grid: np.ndarray, n_channels: int) -> np.ndarray:
    """Transform a batch of 2048 grids into a one-hot encoded tensor.
    Expects grid of shape (batch_size, width, height).
    Returns tensor of shape (batch_size, n_channels, width, height).
    """
    exponents = np.log2(grid, where=(grid > 0), out=np.zeros_like(grid, dtype=float)).astype(int)
    one_hot_grid = np.eye(n_channels, dtype=np.float32)[exponents]

    return np.moveaxis(one_hot_grid, -1, 0)


def from_one_hot(one_hot_grid: np.ndarray) -> np.ndarray:
    """Reverse the one-hot encoded tensor back to the original grid values.
    Takes as input a tensor of shape (n_channels, width, height).
    """
    exponents = np.argmax(one_hot_grid, axis=0)
    grid = 2 ** exponents
    grid[grid == 1] -= 1
    return grid

def to_log2(grid: np.ndarray, n_channels: int) -> np.ndarray:
    """Encode each tile as its exponent, scaled by the highest one"""
    exponents = np.log2(grid, where=(grid > 0), out=np.zeros_like(grid, dtype=float))
    return exponents.astype(np.float32) / (n_channels - 1)

def from_log2(log2_grid: np.ndarray, n_channels: int) -> np.ndarray:
    """Reverse the log2 encoding back to the original grid values"""
    grid =  2 ** (log2_grid * (n_channels - 1))
    grid[grid == 1] -= 1
    return grid

def build_representation(
        representation_kind: str, n_channels: int
    ) -> Callable[[np.ndarray], np.ndarray]:
    """Return the function encoding a grid in the given representation.

    The encoded grids have shape (channels, width, height), with a single channel
    for all the representations but the one hot.
    """
    if representation_kind == "raw":
        return lambda x: x[np.newaxis]

    if representation_kind == "log2":
        return lambda x: to_log2(x, n_channels)[np.newaxis]

    if representation_kind == "one_hot":
        return lambda x: to_one_hot(x, n_channels)

    raise ValueError("Invalid representation kind")
