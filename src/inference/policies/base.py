"""Base class shared by all the policies"""

from abc import ABC, abstractmethod

import numpy as np

class BasePolicy(ABC):  # pylint: disable=too-few-public-methods
    """A way of choosing an action from the grid"""

    @abstractmethod
    def choose_action(self, grid: np.ndarray) -> int:
        """Return the action to play on the given grid"""
