"""PPOAgent: stable-baselines3 PPO behind the framework's Agent interface.

Wiring:
    - Takes a gymnasium-compatible env factory (see make_gym_pair_env).
    - Wraps in either DummyVecEnv (single process) or SubprocVecEnv (parallel
      workers); the framework's env factory is already a zero-arg callable so
      SubprocVecEnv works directly.
    - Optionally wraps with VecNormalize for running obs / reward normalisation,
      which PPO benefits a lot from.
    - Defaults to a smaller MLP (32x32) since the observation is low-dim.

Every hyperparameter goes through `ppo_kwargs`. To swap in SAC/A2C/etc., write
an analogous class and register it in `agent/factory.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from .base import Agent


class PPOAgent(Agent):
    """sb3 PPO behind the framework's Agent interface."""

    def __init__(
        self,
        env_fn: Callable[[], Any],
        policy: str = "MlpPolicy",
        n_envs: int = 1,
        normalize_obs: bool = True,
        normalize_reward: bool = True,
        clip_obs: float = 10.0,
        clip_reward: float = 10.0,
        net_arch=(32, 32),
        seed: int | None = 0,
        ppo_kwargs: dict[str, Any] | None = None,
    ):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

        self._PPO = PPO
        self._VecNormalize = VecNormalize

        self.env_fn = env_fn
        self.n_envs = int(n_envs)
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward

        if self.n_envs > 1:
            # Each SubprocVecEnv worker is a separate process that initialises its
            # own BLAS/OpenMP thread pool. With N workers x M cores that's N*M
            # threads, whose per-thread buffers exhaust memory (OpenBLAS "memory
            # allocation failed" -> the process tree gets killed). Pin every worker
            # to a single BLAS thread; set before spawn so children inherit it.
            # setdefault() respects an explicit user override.
            import os
            for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                         "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ.setdefault(_var, "1")
            vec_env = SubprocVecEnv([env_fn for _ in range(self.n_envs)])
            # The policy update runs in this (main) process; one torch thread is
            # plenty for the tiny MLP and avoids contending with the workers.
            import torch
            torch.set_num_threads(1)
        else:
            vec_env = DummyVecEnv([env_fn])

        if normalize_obs or normalize_reward:
            vec_env = VecNormalize(
                vec_env,
                norm_obs=normalize_obs,
                norm_reward=normalize_reward,
                clip_obs=clip_obs,
                clip_reward=clip_reward,
            )
        self.vec_env = vec_env

        ppo_kwargs = dict(ppo_kwargs or {})
        ppo_kwargs.setdefault("verbose", 0)
        if seed is not None:
            ppo_kwargs.setdefault("seed", seed)

        # Merge the small-net default into policy_kwargs unless user overrode.
        policy_kwargs = dict(ppo_kwargs.pop("policy_kwargs", {}) or {})
        policy_kwargs.setdefault("net_arch", list(net_arch))
        ppo_kwargs["policy_kwargs"] = policy_kwargs

        self.model = PPO(policy, vec_env, **ppo_kwargs)

    # ----- Agent API ------------------------------------------------------

    def predict(self, obs, deterministic: bool = False):
        if isinstance(self.vec_env, self._VecNormalize) and self.normalize_obs:
            obs = self.vec_env.normalize_obs(np.asarray(obs, dtype=np.float32))
        return self.model.predict(obs, deterministic=deterministic)

    def learn(self, total_timesteps: int, **kwargs: Any) -> "PPOAgent":
        self.model.learn(total_timesteps=total_timesteps, **kwargs)
        return self

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(p))
        if isinstance(self.vec_env, self._VecNormalize):
            self.vec_env.save(str(p.with_suffix(".vecnorm.pkl")))

    @classmethod
    def load(cls, path: str, env: Any = None) -> "PPOAgent":
        raise NotImplementedError(
            "Re-create PPOAgent with the same env_fn and call self.model = "
            "PPO.load(path, env=self.vec_env)."
        )

    def close(self) -> None:
        """Release SubprocVecEnv workers explicitly."""
        try:
            self.vec_env.close()
        except Exception:
            pass
