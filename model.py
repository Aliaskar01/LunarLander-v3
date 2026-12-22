"""Neural network used by the DQN agent for LunarLander-v3."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DQN(nn.Module):
    """A small fully connected Q-network.

    The network receives the 8-dimensional LunarLander state and predicts one
    Q-value for each discrete action. The agent later chooses the action with
    the largest predicted Q-value when it wants to exploit learned knowledge.
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_size: int = 128,
    ) -> None:
        """Create the neural network layers.

        Args:
            state_size: Number of values in the environment observation.
            action_size: Number of discrete actions available to the agent.
            hidden_size: Number of neurons in each hidden layer.
        """

        super().__init__()

        if state_size <= 0:
            raise ValueError("state_size must be positive.")
        if action_size <= 0:
            raise ValueError("action_size must be positive.")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize linear layers with values suitable for ReLU networks."""

        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, states: Tensor) -> Tensor:
        """Return Q-values for a batch of states."""

        return self.network(states)
