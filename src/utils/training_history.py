"""What is recorded at each episode of a training"""

from dataclasses import dataclass, field
from typing import List

@dataclass
class TrainingHistory:
    """One value per episode for each quantity"""

    final_scores: List[float] = field(default_factory=list)
    max_values: List[float] = field(default_factory=list)
    useless_moves: List[float] = field(default_factory=list)
    valid_moves: List[float] = field(default_factory=list)
    epsilon: List[float] = field(default_factory=list)
    loss: List[float] = field(default_factory=list)

# Header of each quantity in the results file -> TrainingHistory field, in writing order
SECTIONS = {
    "Final score:": "final_scores",
    "Max value reached:": "max_values",
    "Useless moves:": "useless_moves",
    "Valid moves:": "valid_moves",
    "Epsilon:": "epsilon",
    "Loss:": "loss",
}
