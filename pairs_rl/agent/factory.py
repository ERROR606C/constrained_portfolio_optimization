"""Agent factory — single entry point for swapping algorithms.

Usage:
    agent = make_agent("ppo", env_fn=my_env_fn, ppo_kwargs={"learning_rate": 1e-4})
    agent.learn(50_000)

The factory deliberately constructs *only the requested* class (and lazy-imports
its dependencies), so a framework consumer that wants PPO never needs SAC's
deps installed.

When we add SAC / A2C / DDPG, they go here as `"sac"`, `"a2c"`, etc., each
following the same Agent interface.
"""

from __future__ import annotations

from typing import Any, Callable

from .base import Agent


_REGISTRY: dict[str, str] = {
    "ppo": "pairs_rl.agent.ppo_agent.PPOAgent",
    "a2c": "pairs_rl.agent.a2c_agent.A2CAgent",
    "random": "pairs_rl.agent.random_agent.RandomAgent",
}


def register_agent(name: str, dotted_path: str) -> None:
    """Register a new agent under a short name."""
    _REGISTRY[name.lower()] = dotted_path


def make_agent(name: str, **kwargs: Any) -> Agent:
    """Instantiate an agent by short name (e.g. 'ppo')."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"unknown agent '{name}'. registered: {sorted(_REGISTRY)}")
    module_path, class_name = _REGISTRY[key].rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**kwargs)
