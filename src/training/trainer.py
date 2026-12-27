"""Training loop of the agent"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from agent.dqn_agent import DQNAgent, Experience
from game.env import Game2048Env
from training.checkpoints import Checkpointer
from utils.training_history import TrainingHistory

@dataclass
class EpisodeStats:
    """What happened in one game"""

    total_reward: int = 0
    max_value: int = 0
    useless_moves: int = 0
    valid_moves: int = 0

class Trainer:
    """Alternate one game, stored in the replay buffer, and one training step"""

    def __init__(
            self,
            agent: DQNAgent,
            game_env: Game2048Env,
            encode_function: Callable[[np.ndarray], np.ndarray],
            *,
            print_every: int = 10,
            scale_reward: Callable[[float], float] = lambda reward: reward
        ):
        self.agent = agent
        self.game_env = game_env
        self.encode_function = encode_function
        self.print_every = print_every
        # Only for what the agent learns from: the scores recorded are the ones of the game
        self.scale_reward = scale_reward

    def train(self, n_episodes: int, checkpointer: Checkpointer = None) -> TrainingHistory:
        """Train the agent for the given number of episodes, saving its weights if there is
        a checkpointer"""
        history = TrainingHistory()

        for episode in range(n_episodes):
            is_print_episode = (episode + 1) % self.print_every == 0
            if is_print_episode:
                print(f"Episode {episode + 1}/{n_episodes}", flush=True)

            self.agent.loss = None
            stats = self.play_episode()
            if checkpointer is not None:
                checkpointer.after_game(episode + 1, stats.total_reward)
            self.agent.train_step(episode)
            if checkpointer is not None:
                checkpointer.after_learning(episode + 1)
            self._record(history, stats)

            if is_print_episode:
                self._print_averages(history)

        if checkpointer is not None:
            checkpointer.save_last()

        return history

    def play_episode(self) -> EpisodeStats:
        """Play a game, storing its moves in the replay buffer of the agent.

        The agent chooses only among the moves that change the grid.

        The move that ends the game is stored as terminal: nothing comes after it.
        """
        stats = EpisodeStats()
        state = self.game_env.reset()
        encoded_state = self.encode_function(state)
        valid_actions = self.game_env.valid_actions(state)
        done = False

        while not done:
            action, _ = self.agent.choose_action(
                encoded_state, training=True, valid_actions=valid_actions
            )
            next_state, done, reward = self.game_env.step(state, action)

            if not done and np.array_equal(next_state, state):
                stats.useless_moves += 1
            else:
                stats.valid_moves += 1

            encoded_next_state = self.encode_function(next_state)
            valid_actions = self.game_env.valid_actions(next_state)
            self.agent.store_to_buffer(Experience(
                encoded_state, action, self.scale_reward(reward), encoded_next_state, done,
                valid_actions
            ))

            stats.max_value = max(stats.max_value, np.max(next_state))
            stats.total_reward += reward
            state, encoded_state = next_state, encoded_next_state

        return stats

    def _record(self, history: TrainingHistory, stats: EpisodeStats) -> None:
        """Add an episode to the history"""
        history.final_scores.append(stats.total_reward)
        history.max_values.append(stats.max_value)
        history.useless_moves.append(stats.useless_moves)
        history.valid_moves.append(stats.valid_moves)
        history.epsilon.append(self.agent.epsilon)
        # There is no loss until the replay buffer holds a batch
        loss = self.agent.loss
        history.loss.append(float("nan") if loss is None else loss.item())

    def _print_averages(self, history: TrainingHistory) -> None:
        """Print the averages of the last episodes"""
        average_reward = np.sum(history.final_scores[-self.print_every:]) / self.print_every
        average_max_value = np.sum(history.max_values[-self.print_every:]) / self.print_every
        print(f"Average total reward: {average_reward}", flush=True)
        print(f"Average max value reached: {average_max_value}\n", flush=True)
