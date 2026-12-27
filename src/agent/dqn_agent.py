"""Deep Q-learning agent"""

from collections import deque
import random
import copy
from pathlib import Path

import numpy as np
import torch as th
from torch import nn

from utils.import_params_json import load_config, resolve
from agent.device import resolve_device
from agent.epsilon_update import ExponentialDecay, MultiplicativeDecay

# Every hyperparameter can be overridden by an argument and is kept as an attribute:
# grouping them would change how the parameters file is organised
class DQNAgent:  # pylint: disable=too-many-instance-attributes
    """Handles
    - decision making
    - replay buffer
    - training"""
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
    def __init__(self, params_path: Path, model: nn.Module, loss_function: int = None,
                 optimizer: th.optim.Optimizer = None, grid_size: int = None,
                 action_size: int = None, gamma: float = None,
                 epsilon: float = None, epsilon_decay: float = None,
                 epsilon_min: float = None, buffer_maxlen: int = None,
                 batch_size: int = None, target_update_freq: int = None,
                 learn_iterations: int = None, explore_for: int = None,
                 steps_ahead: int = None, n_channels: int = None,
                 epsilon_decay_kind: str = None, tau: float = None,
                 device: str = None):
        """Initialise the agent with the parameters.

        The model is moved to the device in place, so an optimizer already built on
        its parameters stays valid.
        """

        params = load_config(params_path, ["agent"]).get("agent", {})
        self.grid_size = resolve(grid_size, params, "grid_size", 4)
        self.action_size = resolve(action_size, params, "action_size", 4)
        self.gamma = resolve(gamma, params, "gamma", 0.95)
        self.epsilon = resolve(epsilon, params, "epsilon", 1.0)
        self.epsilon_decay = resolve(epsilon_decay, params, "epsilon_decay", 0.995)
        self.epsilon_min = resolve(epsilon_min, params, "epsilon_min", 0.01)
        self.buffer_maxlen = resolve(buffer_maxlen, params, "buffer_maxlen", 2000)
        self.batch_size = resolve(batch_size, params, "batch_size", 32)
        self.target_update_freq = resolve(target_update_freq, params, "target_update_freq", 10)
        self.learn_iterations = resolve(learn_iterations, params, "learn_iterations", 1)
        self.n_channels = resolve(n_channels, params, "n_channels", 11)
        self.epsilon_decay_kind = resolve(
            epsilon_decay_kind, params, "epsilon_decay_kind", "multiply"
        )
        self.explore_for = resolve(explore_for, params, "explore_for", 500)
        self.steps_ahead = resolve(steps_ahead, params, "steps_ahead", 1)
        self.tau = resolve(tau, params, "tau", 0.001)
        self.device = resolve_device(resolve(device, params, "device", "cpu"))

        if self.epsilon_decay_kind == "exponential":
            self.epsilon_update_class = ExponentialDecay(params_path)
        elif self.epsilon_decay_kind == "multiply":
            self.epsilon_update_class = MultiplicativeDecay(params_path)
        else:
            raise ValueError("Invalid epsilon decay kind")

        self.replay_buffer = deque(maxlen=self.buffer_maxlen)
        self.n_step_buffer = deque(maxlen=self.steps_ahead)
        self.state_size = self.grid_size * self.grid_size
        self.model = model.to(self.device)
        self.target_model= self._clone_model(self.model)
        self.loss_function = loss_function
        self.optimizer = optimizer

        self.loss = None
        self.current_state_values = None

    def _clone_model(self, model: nn.Module) -> nn.Module:
        """Properly clones a PyTorch model."""
        model_clone = copy.deepcopy(model)  # Deep copy ensures all parameters are new
        model_clone.load_state_dict(model.state_dict())  # Copy weights
        model_clone.eval()  # Set to eval mode
        return model_clone

    def store_to_buffer(self, state: np.ndarray, action: int, reward: int, next_state: np.ndarray,
                        done: bool):
        """Store the experience to the replay buffer as (state, action, reward, next_state, done)"""
        self.replay_buffer.append((state, action, reward, next_state, done))

    def _compute_q_values(self, minibatch: list) -> tuple[th.Tensor, th.Tensor]:
        """Compute the Q values of the actions taken and their targets"""
        states, actions, rewards, next_states, dones = zip(*minibatch)

        states = th.tensor(np.array(states), dtype=th.float32, device=self.device)
        next_states = th.tensor(
            np.array(next_states), dtype=th.float32, device=self.device
        )
        actions = th.tensor(actions, dtype=th.int64, device=self.device)
        rewards = th.tensor(rewards, dtype=th.float32, device=self.device)
        non_terminal_mask = 1 - th.tensor(dones, dtype=th.float32, device=self.device)

        current_q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        # There are no future rewards after a terminal state
        next_q_values = self.target_model(next_states).max(dim=1)[0] * non_terminal_mask

        return current_q_values, rewards + self.gamma * next_q_values

    def train_step(self, episode: int):
        """Train the model using the experiences from the replay buffer"""
        if len(self.replay_buffer) < self.batch_size:
            print(f"Episode: {episode}, Not enough samples in the replay buffer")
            return

        self.model.train()
        for _ in range(self.learn_iterations):
            minibatch = random.sample(self.replay_buffer, self.batch_size)
            self.current_state_values, target_q_values = self._compute_q_values(minibatch)

            self.loss = self.loss_function(self.current_state_values, target_q_values)
            self.optimizer.zero_grad()
            self.loss.backward()
            self.optimizer.step()

        # Update the epsilon value
        self.epsilon = self.epsilon_update_class.update(self.epsilon, episode)

        if episode % self.target_update_freq == 0:
            self._update_target_model_weights()

    def choose_action(self, state: np.ndarray, training: bool=True):
        """Choose an exploration or exploitation based on the epsilon-greedy policy
        and track if the action is exploration or exploitation"""

        if training and np.random.rand() <= self.epsilon:
            # Exploration: return a random number between 0 and 4
            action = np.random.choice(self.action_size)
            is_exploration = True
        else:
            # Exploitation: return the action with the highest Q value
            state = th.tensor(state, dtype=th.float32, device=self.device)
            q_values = self.model(state.unsqueeze(0))
            action = np.argmax(q_values.detach().cpu().numpy())
            is_exploration = False
        return action, is_exploration

    def _update_target_model_weights(self):
        """Update the target model"""
        self.target_model.load_state_dict(self.model.state_dict())
        self.model.train()

    def save(self, path: Path):
        """Save the model weights"""
        th.save(self.model.state_dict(), path)

    def load(self, path: Path):
        """Load the model weights, whichever device they were saved from"""
        self.model.load_state_dict(th.load(path, map_location=self.device))
        self.target_model.load_state_dict(self.model.state_dict())
