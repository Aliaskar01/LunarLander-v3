"""Array-backed replay memory. `done` means true MDP termination only."""
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int | None = None):
        if capacity <= 0:
            raise ValueError('capacity must be positive')
        self.capacity, self.position, self.size = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.states = self.next_states = None
        self.actions = np.empty((capacity, 1), np.int64)
        self.rewards = np.empty((capacity, 1), np.float32)
        self.dones = np.empty((capacity, 1), np.float32)

    def __len__(self):
        return self.size

    def push(self, state, action, reward, next_state, done):
        if self.states is None:
            self.states = np.empty((self.capacity, len(state)), np.float32)
            self.next_states = np.empty_like(self.states)
        i = self.position
        self.states[i], self.next_states[i] = state, next_state
        self.actions[i], self.rewards[i], self.dones[i] = action, reward, done
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        if not 0 < batch_size <= self.size:
            raise ValueError('batch_size must be positive and fit the buffer')
        idx = self.rng.choice(self.size, batch_size, replace=False)
        return tuple(torch.as_tensor(a[idx], device=device) for a in
                     (self.states, self.actions, self.rewards, self.next_states, self.dones))
