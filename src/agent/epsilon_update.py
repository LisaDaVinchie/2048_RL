"""Strategies to decrease the exploration rate during the training"""

import math
from abc import ABC, abstractmethod
from pathlib import Path

from utils.import_params_json import load_config, resolve

class EpsilonDecay(ABC):  # pylint: disable=too-few-public-methods
    """Base class of the strategies, configured by the agent section of the parameters file"""

    def __init__(self, params_path: Path, epsilon_decay: float = None, epsilon_min: float = None):
        params = load_config(params_path, ["agent"]).get("agent", {})
        self.epsilon_decay = resolve(epsilon_decay, params, "epsilon_decay", 0.995)
        self.epsilon_min = resolve(epsilon_min, params, "epsilon_min", 0.01)

    @abstractmethod
    def update(self, epsilon: float, episode: int) -> float:
        """Return the new epsilon, never lower than the minimum"""

class ExponentialDecay(EpsilonDecay):  # pylint: disable=too-few-public-methods
    """Bring epsilon closer to its minimum by a factor exp(-epsilon_decay * episode)"""

    def update(self, epsilon: float, episode: int) -> float:
        if epsilon <= self.epsilon_min:
            return self.epsilon_min

        decay = math.exp(-self.epsilon_decay * episode)
        return self.epsilon_min + (epsilon - self.epsilon_min) * decay

class MultiplicativeDecay(EpsilonDecay):  # pylint: disable=too-few-public-methods
    """Multiply epsilon by epsilon_decay at each episode"""

    def update(self, epsilon: float, episode: int) -> float:
        return max(self.epsilon_min, epsilon * self.epsilon_decay)
