"""DQN agent that learns to solve LunarLander-v3 without RL frameworks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import DQN
from array_replay import ReplayBuffer


@dataclass(frozen=True)
class AgentConfig:
    """Hyperparameters required by the DQN algorithm."""

    learning_rate: float = 0.001
    gamma: float = 0.99
    batch_size: int = 64
    memory_size: int = 100_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    target_update: int = 1_000
    hidden_size: int = 128
    gradient_clip_norm: float = 10.0


class DQNAgent:
    """Deep Q-Network agent with replay memory and a target network."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        config: AgentConfig,
        device: torch.device,
        seed: int,
    ) -> None:
        """Initialize neural networks, optimizer and replay memory."""

        self.state_size = state_size
        self.action_size = action_size
        self.config = config
        self.device = device
        self.epsilon = config.epsilon_start
        self.learn_steps = 0
        self.rng = np.random.default_rng(seed)

        self.policy_network = DQN(
            state_size=state_size,
            action_size=action_size,
            hidden_size=config.hidden_size,
        ).to(device)
        self.target_network = DQN(
            state_size=state_size,
            action_size=action_size,
            hidden_size=config.hidden_size,
        ).to(device)
        self.update_target_network()
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=config.learning_rate,
        )
        self.replay_buffer = ReplayBuffer(
            capacity=config.memory_size,
            seed=seed,
        )

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Choose an action using epsilon-greedy exploration."""

        should_explore = training and self.rng.random() < self.epsilon
        if should_explore:
            return int(self.rng.integers(self.action_size))

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        self.policy_network.eval()
        with torch.no_grad():
            q_values = self.policy_network(state_tensor)
        if training:
            self.policy_network.train()

        return int(torch.argmax(q_values, dim=1).item())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition in replay memory."""

        self.replay_buffer.push(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
        )

    def learn(self) -> float | None:
        """Run one DQN optimization step if enough samples are available."""

        if len(self.replay_buffer) < self.config.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            batch_size=self.config.batch_size,
            device=self.device,
        )

        current_q_values = self.policy_network(states).gather(1, actions)

        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(dim=1, keepdim=True)[0]
            target_q_values = rewards + (
                self.config.gamma * next_q_values * (1.0 - dones)
            )

        loss = F.smooth_l1_loss(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=self.config.gradient_clip_norm,
        )
        self.optimizer.step()

        self.learn_steps += 1
        return float(loss.item())

    def update_target_network(self) -> None:
        """Copy policy-network weights into the target network."""

        self.target_network.load_state_dict(self.policy_network.state_dict())

    def decay_epsilon(self) -> None:
        """Reduce exploration after an episode while keeping a minimum value."""

        self.epsilon = max(
            self.config.epsilon_end,
            self.epsilon * self.config.epsilon_decay,
        )

    def save(self, path: Path, metadata: dict | None = None) -> None:
        """Save the trained policy network and metadata to disk."""

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.policy_network.state_dict(),
                "target_state_dict": self.target_network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "state_size": self.state_size,
                "action_size": self.action_size,
                "config": asdict(self.config),
                "epsilon": self.epsilon,
                "learn_steps": self.learn_steps,
                "metadata": metadata or {},
            },
            path,
        )

    def load(self, path: Path) -> dict[str, Any]:
        """Load network weights from a checkpoint file."""

        if not path.exists():
            raise FileNotFoundError(
                f"Model file was not found: {path}. Run `python train.py` first."
            )

        checkpoint = torch.load(path, map_location=self.device, weights_only=True)

        checkpoint_state_size = int(checkpoint["state_size"])
        checkpoint_action_size = int(checkpoint["action_size"])
        if checkpoint_state_size != self.state_size:
            raise ValueError(
                f"Checkpoint state size is {checkpoint_state_size}, "
                f"but environment state size is {self.state_size}."
            )
        if checkpoint_action_size != self.action_size:
            raise ValueError(
                f"Checkpoint action size is {checkpoint_action_size}, "
                f"but environment action size is {self.action_size}."
            )

        self.policy_network.load_state_dict(checkpoint["model_state_dict"])
        self.target_network.load_state_dict(
            checkpoint.get("target_state_dict", checkpoint["model_state_dict"])
        )
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.epsilon = float(checkpoint.get("epsilon", self.config.epsilon_end))
        self.learn_steps = int(checkpoint.get("learn_steps", 0))
        self.policy_network.eval()
        self.target_network.eval()

        return checkpoint
