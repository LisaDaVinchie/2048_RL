"""Save the weights of the agent during a training"""

from pathlib import Path
from typing import Callable

class Checkpointer:
    """Keep the weights of every N episodes, the last ones and the best ones"""

    def __init__(self, folder: Path, save_weights: Callable[[Path], None], every: int):
        """`save_weights` writes the current weights to the path it is given"""
        if every < 1:
            raise ValueError(f"The checkpoints must be at least 1 episode apart, got {every}")

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.save_weights = save_weights
        self.every = every
        self.best_score = float("-inf")
        self.best_episode = None

    @property
    def last(self) -> Path:
        """Most recent weights"""
        return self.folder / "last.pth"

    @property
    def best(self) -> Path:
        """Weights that played the game with the highest score"""
        return self.folder / "best.pth"

    def periodic(self, episode: int) -> Path:
        """Weights after the given number of episodes"""
        return self.folder / f"episode_{episode:04}.pth"

    def after_game(self, episode: int, score: float) -> None:
        """Save the weights if their game is the best one.

        To be called before the agent learns again: its weights would not be
        the ones that played the game anymore.
        """
        if score > self.best_score:
            self.best_score = score
            self.best_episode = episode
            self.save_weights(self.best)

    def after_learning(self, episode: int) -> None:
        """Save the weights every N episodes"""
        if episode % self.every == 0:
            self.save_weights(self.periodic(episode))
            self.save_last()

    def save_last(self) -> None:
        """Save the most recent weights"""
        self.save_weights(self.last)
