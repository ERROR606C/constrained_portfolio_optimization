"""A2CAgent: stable-baselines3 A2C behind the framework's Agent interface.

Mirrors PPOAgent almost exactly — same env-factory wiring, same optional
VecNormalize, same SubprocVecEnv thread-pinning — so the two are drop-in
comparable for the constraint study. The only real differences are A2C's
hyperparameter surface (it has no `batch_size`, `n_epochs`, or `clip_range`;
it updates once per rollout of `n_steps`) which is why this takes `a2c_kwargs`
rather than `ppo_kwargs`.

A2C is on-policy like PPO, so it benefits from the same parallel-env collection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from .base import Agent


class A2CAgent(Agent):
    """sb3 A2C behind the framework's Agent interface."""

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
        a2c_kwargs: dict[str, Any] | None = None,
    ):
        from stable_baselines3 import A2C
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

        self._A2C = A2C
        self._VecNormalize = VecNormalize

        self.env_fn = env_fn
        self.n_envs = int(n_envs)
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward

        if self.n_envs > 1:
            # Same rationale as PPOAgent: pin every SubprocVecEnv worker to one
            # BLAS thread (set before spawn so children inherit) to avoid
            # N_workers x M_cores thread pools exhausting memory.
            import os
            for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                         "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                os.environ.setdefault(_var, "1")
            vec_env = SubprocVecEnv([env_fn for _ in range(self.n_envs)])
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

        a2c_kwargs = dict(a2c_kwargs or {})
        a2c_kwargs.setdefault("verbose", 0)
        if seed is not None:
            a2c_kwargs.setdefault("seed", seed)

        policy_kwargs = dict(a2c_kwargs.pop("policy_kwargs", {}) or {})
        policy_kwargs.setdefault("net_arch", list(net_arch))
        a2c_kwargs["policy_kwargs"] = policy_kwargs

        self.model = A2C(policy, vec_env, **a2c_kwargs)

    # ----- Agent API ------------------------------------------------------

    def predict(self, obs, deterministic: bool = False):
        if isinstance(self.vec_env, self._VecNormalize) and self.normalize_obs:
            obs = self.vec_env.normalize_obs(np.asarray(obs, dtype=np.float32))
        return self.model.predict(obs, deterministic=deterministic)

    def learn(self, total_timesteps: int, **kwargs: Any) -> "A2CAgent":
        self.model.learn(total_timesteps=total_timesteps, **kwargs)
        return self

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(p))
        if isinstance(self.vec_env, self._VecNormalize):
            self.vec_env.save(str(p.with_suffix(".vecnorm.pkl")))

    @classmethod
    def load(cls, path: str, env: Any = None) -> "A2CAgent":
        raise NotImplementedError(
            "Re-create A2CAgent with the same env_fn and call self.model = "
            "A2C.load(path, env=self.vec_env)."
        )

    def close(self) -> None:
        """Release SubprocVecEnv workers explicitly."""
        try:
            self.vec_env.close()
        except Exception:
            pass
