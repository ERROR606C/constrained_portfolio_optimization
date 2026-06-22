"""Agent abstract base class.

Interface aligned with stable-baselines3 so swapping algorithms is trivial:

    predict(obs, deterministic) -> (action, state)
    learn(total_timesteps, **kwargs) -> self
    save(path) -> None
    load(path, env=None) -> Agent              (classmethod)

`act(obs)` is preserved as a thin alias over `predict(...)` for the
smoke-test pipeline. Real RL agents wrap an underlying library's model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: Any
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class Agent(ABC):
    """Common interface for every policy in the framework."""

    @abstractmethod
    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[Any, Any]:
        """Return (action, internal_state) for a single observation."""

    # ----- convenience / smoke-test API -----------------------------------

    def act(self, obs: np.ndarray) -> Any:
        action, _ = self.predict(obs, deterministic=False)
        return action

    def observe(self, transition: Transition) -> None:
        """Default no-op; on-policy learners that use `learn()` ignore this."""

    # ----- learning + persistence -----------------------------------------

    def learn(self, total_timesteps: int, **kwargs: Any) -> "Agent":
        """Train for `total_timesteps` env steps. Default: no-op (no learning)."""
        return self

    def save(self, path: str) -> None:
        raise NotImplementedError("save() not implemented for this agent")

    @classmethod
    def load(cls, path: str, env: Any = None) -> "Agent":
        raise NotImplementedError("load() not implemented for this agent")
