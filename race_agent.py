"""PyTorch DeepRacer agent for CS7642 Project 4.

The project handout asks custom agents to inherit from ``src.agents.Agent`` and
to work with the flattened observations returned by ``src.utils.make_environment``.
This module provides a compact actor-critic policy that can be evaluated by the
provided utilities and trained by a custom PPO/A2C-style loop.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from torch.distributions import Categorical, Independent, Normal

from src.agents import Agent
from src.transforms import EncodeObservation


DEFAULT_AGENT_PARAMS = Path(__file__).resolve().parent / "configs" / "agent_params.json"


def _initialize(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.01) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class RaceAgent(Agent):
    """CNN actor-critic policy for stereo-camera + LiDAR DeepRacer observations.

    The default repository configuration uses a discrete action space with
    stereo cameras and LiDAR, matching the project guidance. The class also
    supports the continuous two-dimensional action space described in
    ``packages/README.md``.
    """

    def __init__(
        self,
        environment: Any | None = None,
        action_space: spaces.Space | None = None,
        hidden_dim: int = 256,
        name: str = "race_agent",
    ) -> None:
        super().__init__(name=name)
        self.architecture = "v2"
        self.action_space = action_space or getattr(environment, "action_space", None)
        if self.action_space is None:
            self.action_space = self._action_space_from_config(DEFAULT_AGENT_PARAMS)

        self.encoder = EncodeObservation()
        latent_dim = 128
        # Shared trunk + light actor/critic decoupling (minimal v2 upgrade).
        self.shared = nn.Sequential(
            _initialize(nn.Linear(latent_dim, hidden_dim)),
            nn.Tanh(),
            _initialize(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.actor_tower = nn.Sequential(
            _initialize(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.critic_tower = nn.Sequential(
            _initialize(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.value_head = _initialize(nn.Linear(hidden_dim, 1), std=1.0)

        if isinstance(self.action_space, spaces.Discrete):
            self.is_discrete = True
            self.policy_head = _initialize(nn.Linear(hidden_dim, self.action_space.n), std=0.01)
            self.log_std = None
        elif isinstance(self.action_space, spaces.Box):
            self.is_discrete = False
            action_dim = int(np.prod(self.action_space.shape))
            self.policy_head = _initialize(nn.Linear(hidden_dim, action_dim), std=0.01)
            self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        else:
            raise TypeError(f"Unsupported action space: {self.action_space!r}")

    @staticmethod
    def _action_space_from_config(path: Path) -> spaces.Space:
        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        action_space_type = config.get("action_space_type")
        if action_space_type == "discrete" or isinstance(config["action_space"], list):
            return spaces.Discrete(len(config["action_space"]))
        if action_space_type == "continuous" or isinstance(config["action_space"], dict):
            return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        raise ValueError(f"Could not infer action space from {path}")

    def _as_batch(self, observation: torch.Tensor | np.ndarray) -> torch.Tensor:
        if not torch.is_tensor(observation):
            observation = torch.as_tensor(observation, dtype=torch.float32)
        observation = observation.to(next(self.parameters()).device, dtype=torch.float32)
        if observation.dim() == 1:
            observation = observation.unsqueeze(0)
        return observation

    def forward(self, observation: torch.Tensor | np.ndarray) -> tuple[torch.distributions.Distribution, torch.Tensor]:
        """Return the policy distribution and value estimate for a batch."""
        observation = self._as_batch(observation)
        # DeepRacer sensors can occasionally emit non-finite values (especially LiDAR);
        # sanitize before encoding to avoid invalid distribution parameters.
        observation = torch.nan_to_num(observation, nan=0.0, posinf=1.0, neginf=0.0)
        features = self.encoder(observation)
        features = torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
        shared_features = self.shared(features)
        shared_features = torch.nan_to_num(shared_features, nan=0.0, posinf=1.0, neginf=-1.0)
        actor_features = self.actor_tower(shared_features)
        critic_features = self.critic_tower(shared_features)
        actor_features = torch.nan_to_num(actor_features, nan=0.0, posinf=1.0, neginf=-1.0)
        critic_features = torch.nan_to_num(critic_features, nan=0.0, posinf=1.0, neginf=-1.0)
        value = self.value_head(critic_features).squeeze(-1)
        value = torch.nan_to_num(value, nan=0.0, posinf=1.0, neginf=-1.0)

        if self.is_discrete:
            logits = self.policy_head(actor_features)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
            distribution = Categorical(logits=logits)
        else:
            mean = torch.tanh(self.policy_head(actor_features))
            std = self.log_std.exp().expand_as(mean)
            mean = torch.nan_to_num(mean, nan=0.0, posinf=1.0, neginf=-1.0)
            std = torch.nan_to_num(std, nan=1.0, posinf=5.0, neginf=1e-3)
            std = torch.clamp(std, min=1e-3)
            distribution = Independent(Normal(mean, std), 1)

        return distribution, value

    @torch.no_grad()
    def get_action(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Return a deterministic action for demos/evaluation utilities."""
        distribution, _ = self.forward(x)
        if self.is_discrete:
            return torch.argmax(distribution.logits, dim=-1)

        action = distribution.mean
        return torch.clamp(action, -1.0, 1.0)

    def sample_action(
        self,
        observation: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action and return ``(action, log_probability, value)``."""
        distribution, value = self.forward(observation)
        action = distribution.sample()
        if not self.is_discrete:
            action = torch.clamp(action, -1.0, 1.0)
        log_prob = distribution.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(
        self,
        observation: torch.Tensor | np.ndarray,
        action: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(log_probability, entropy, value)`` for training updates."""
        distribution, value = self.forward(observation)
        if not torch.is_tensor(action):
            action = torch.as_tensor(action, device=value.device)
        action = action.to(value.device)
        if self.is_discrete:
            action = action.long().view(-1)
        else:
            action = action.float()

        log_prob = distribution.log_prob(action)
        entropy = distribution.entropy()
        return log_prob, entropy, value

    def save(self, path: str | Path) -> None:
        """Persist model parameters and basic metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "name": self.name,
                "architecture": self.architecture,
                "state_dict": self.state_dict(),
                "is_discrete": self.is_discrete,
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        environment: Any | None = None,
        action_space: spaces.Space | None = None,
        map_location: str | torch.device = "cpu",
    ) -> "RaceAgent":
        """Load a saved agent checkpoint."""
        checkpoint = torch.load(path, map_location=map_location)
        agent = cls(
            environment=environment,
            action_space=action_space,
            name=checkpoint.get("name", "race_agent"),
        )
        try:
            agent.load_state_dict(checkpoint["state_dict"])
        except RuntimeError as exc:
            raise RuntimeError(
                "Checkpoint architecture mismatch. This usually happens when loading an older "
                "RaceAgent checkpoint into the v2 model. Start fresh training or load a v2 checkpoint."
            ) from exc
        return agent


DeepRacerAgent = RaceAgent


def make_agent(environment: Any | None = None, checkpoint_path: str | Path | None = None) -> RaceAgent:
    """Small factory useful from notebooks and evaluation scripts."""
    if checkpoint_path is None:
        return RaceAgent(environment=environment)
    return RaceAgent.load(checkpoint_path, environment=environment)
