"""Policy playing random moves"""

import numpy as np

from .base import BasePolicy

class RandomPolicy(BasePolicy):  # pylint: disable=too-few-public-methods
    """Choose any of the four actions"""

    def choose_action(self, grid: np.ndarray) -> int:
        return np.random.randint(0, 4)
