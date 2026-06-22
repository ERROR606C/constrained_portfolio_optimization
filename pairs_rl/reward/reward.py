"""RewardFunction.

Composed of:
    - a pluggable *base reward* term (SimplePnL or LogReturn out of the box)
    - a list of PenaltyTerm objects (empty by default; populated later)

The reward function returns a scalar reward AND an `info` dict that breaks
down the components. This is useful both for debugging and for any future
Lagrangian / multi-objective extensions, which need the per-term values
without aggregation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .penalty import PenaltyTerm, TransitionContext


class BaseReward(ABC):
    """Pluggable base reward — replaces the hard-coded PnL term."""

    name: str = "reward"

    @abstractmethod
    def __call__(self, ctx: TransitionContext) -> float: ...

    def reset(self) -> None:
        """Per-episode state reset. No-op for stateless rewards.

        Stateful rewards (e.g. the differential Sharpe ratio, which carries
        running moments of the return stream) override this so each episode
        starts from a clean estimator. The env calls it on every `reset()`.
        """
        return None


class SimplePnL(BaseReward):
    """dot(position, asset_returns).

    `asset_returns` is a vector of per-leg simple returns over the step.
    Position is the per-leg dollar exposure (= position_signal * weights).
    Suitable when |w · r| is small and you don't need log-utility shaping.
    """

    name: str = "pnl"

    def __call__(self, ctx: TransitionContext) -> float:
        return float(ctx.pnl)


# Back-compat alias for the original name used in the boilerplate.
BasePnL = SimplePnL


class MeanVarianceReward(BaseReward):
    """pnl - lambda * pnl^2 — single-period mean-variance utility.

    Unlike the Sharpe ratio (scale-invariant, so it gives no guidance on bet
    *size*), this reward has an **interior optimum in leverage**. With per-step
    return pnl = L * x for unit-gross return x (mean mu, var sigma^2) the
    expected reward is

        E[r] = L*mu - lambda*L^2*(sigma^2 + mu^2)

    maximised at  L* = mu / (2*lambda*(sigma^2 + mu^2)) ~= mu / (2*lambda*sigma^2),

    i.e. the classic mean-variance / fractional-Kelly leverage. So the agent is
    actively pushed to a *finite* deployment instead of drifting to the leverage
    cap (log-growth) or being indifferent to scale (differential Sharpe). Larger
    `lam` -> more risk-averse -> smaller optimal leverage.

    The quadratic uses the raw per-step pnl (a stateless variance proxy that also
    charges the squared mean; negligible vs sigma^2 for the small per-step returns
    here). `lam` interacts with the return scale, so it needs tuning/sweeping --
    as a rough guide L* ~ (mu/sigma^2)/(2*lam).
    """

    name: str = "mean_var"

    def __init__(self, lam: float = 0.1, ema: bool = False, eta: float = 0.02):
        self._lam = float(lam)
        self._ema = bool(ema)          # smooth the variance proxy with an EMA of pnl^2
        self._eta = float(eta)         # EMA decay (effective window ~ 1/eta)
        self.reset()

    def reset(self) -> None:
        self._m2 = 0.0                 # running EMA of pnl^2 (variance proxy)

    def __call__(self, ctx: TransitionContext) -> float:
        pnl = float(ctx.pnl)
        if not self._ema:
            return pnl - self._lam * pnl * pnl
        # EMA(pnl^2) is a far lower-variance penalty than the instantaneous pnl^2,
        # giving a smooth, near-deterministic downward gradient at high gross.
        self._m2 += self._eta * (pnl * pnl - self._m2)
        return pnl - self._lam * self._m2


class LogReturnReward(BaseReward):
    """log(1 + position · asset_returns).

    Equivalent to the log of the portfolio value multiplier under a fully
    self-financing policy. Naturally penalises catastrophic losses (the
    limit is -inf as 1 + w · r → 0), which is useful pressure for the agent.

    A small floor (`eps`) keeps log finite if some pathological action ever
    drives the gross return non-positive; the floor is only relevant for
    numerical safety, not policy shaping.
    """

    name: str = "log_return"

    def __init__(self, eps: float = 1e-8):
        self._eps = eps

    def __call__(self, ctx: TransitionContext) -> float:
        gross = 1.0 + float(ctx.pnl)
        return float(np.log(max(gross, self._eps)))


class NetLogReturnReward(BaseReward):
    """log(1 + pnl - cost) — net-of-cost log growth (cost *inside* the log).

    The economically exact one-step log wealth growth when a proportional
    transaction cost is charged on turnover: the cost lowers the wealth
    multiplier that is compounded, so it belongs inside the log rather than
    being subtracted from log(1 + pnl) as a separate additive penalty.

        turnover = ||new_position - prev_position||_1
        reward   = log(1 + pnl - rate * turnover)

    This differs from `LogReturnReward` + a `TransactionCostPenalty(rate)` only
    at O(cost * pnl) — about 1e-7 at 10 bps with gross <= 1 — so the two coincide
    for small costs. The inside-the-log form is the correct one under large costs
    or leverage, where 1 + pnl - cost can cross zero (a cost-inclusive ruin that
    the additive form would miss). Because the cost is already in the base reward,
    do NOT also attach a separate `TransactionCostPenalty` (it would double-charge).

    `rate` is the per-unit-turnover cost (e.g. 10 bps -> 0.001); `rate = 0`
    recovers `LogReturnReward` exactly.
    """

    name: str = "net_log_return"

    def __init__(self, rate: float = 0.001, eps: float = 1e-8):
        self._rate = float(rate)
        self._eps = float(eps)

    def __call__(self, ctx: TransitionContext) -> float:
        turnover = float(np.sum(np.abs(np.asarray(ctx.new_position) - np.asarray(ctx.prev_position))))
        gross = 1.0 + float(ctx.pnl) - self._rate * turnover
        return float(np.log(max(gross, self._eps)))


class DifferentialSharpeReward(BaseReward):
    """Online differential Sharpe ratio (Moody & Saffell, 1998).

    Instead of rewarding the raw per-step return, this rewards the *marginal
    contribution of this step's return to the running Sharpe ratio*. Maintain
    exponential moving averages of the return and its square,

        A_t = A_{t-1} + eta * (R_t - A_{t-1})            # mean
        B_t = B_{t-1} + eta * (R_t^2 - B_{t-1})          # 2nd moment

    and emit the differential Sharpe ratio

                B_{t-1} * dA  -  0.5 * A_{t-1} * dB
        D_t =  ------------------------------------- ,   dA = R_t - A_{t-1}
                    (B_{t-1} - A_{t-1}^2)^{3/2}          dB = R_t^2 - B_{t-1}

    Summed over an episode, sum_t D_t telescopes to (approximately) the Sharpe
    ratio of the return stream, so maximising it maximises Sharpe directly.

    Why this fixes leverage over-betting: D_t is return-per-unit-variance, so
    scaling the position by k scales both R_t and its vol by k and leaves D_t
    ~unchanged — there is no Sharpe gain from leverage, unlike the log-return
    reward whose arithmetic expectation rewards the fat right tail. A wipeout
    (R_t ~= -1) drives dA strongly negative and dB strongly positive, so D_t is
    sharply negative: ruin is penalised on its own terms, not via a clipped log
    floor.

    `eta` is the EMA decay (effective window ~ 1/eta steps). For the first
    `min_obs` steps the moments are still warming up and the denominator is
    ill-conditioned, so the reward is held at 0 while A, B accumulate.
    `R_t = ctx.pnl` is the per-step simple portfolio return (risky + cash leg).
    """

    name: str = "diff_sharpe"

    def __init__(self, eta: float = 0.01, min_obs: int = 10, eps: float = 1e-12):
        self._eta = float(eta)
        self._min_obs = int(min_obs)
        self._eps = float(eps)
        self.reset()

    def reset(self) -> None:
        self._a = 0.0          # EMA of returns           (A_{t-1})
        self._b = 0.0          # EMA of squared returns   (B_{t-1})
        self._n = 0            # steps seen this episode

    def __call__(self, ctx: TransitionContext) -> float:
        r = float(ctx.pnl)
        a_prev, b_prev = self._a, self._b
        d_a = r - a_prev
        d_b = r * r - b_prev
        # update the running moments for next step
        self._a = a_prev + self._eta * d_a
        self._b = b_prev + self._eta * d_b
        self._n += 1
        # warm-up: not enough data for a stable variance estimate yet
        if self._n <= self._min_obs:
            return 0.0
        var = b_prev - a_prev * a_prev
        if var <= self._eps:
            return 0.0
        return float((b_prev * d_a - 0.5 * a_prev * d_b) / (var ** 1.5))


@dataclass
class RewardFunction:
    """Aggregates base reward + (weighted) penalties.

    The framework deliberately leaves `penalties` empty until you add some.
    """

    base: BaseReward = field(default_factory=SimplePnL)
    penalties: Sequence[PenaltyTerm] = field(default_factory=tuple)

    def reset(self) -> None:
        """Reset any stateful terms at the start of an episode."""
        self.base.reset()
        for p in self.penalties:
            reset = getattr(p, "reset", None)
            if callable(reset):
                reset()

    def __call__(self, ctx: TransitionContext) -> tuple[float, dict[str, float]]:
        components: dict[str, float] = {self.base.name: self.base(ctx)}
        for p in self.penalties:
            components[p.name] = float(p(ctx))
        reward = components[self.base.name] - sum(
            p.weight * components[p.name] for p in self.penalties
        )
        components["total"] = reward
        return reward, components

    @staticmethod
    def compute_pnl(prev_position: np.ndarray, asset_returns: np.ndarray) -> float:
        """Convenience helper used by the env to populate TransitionContext."""
        return float(np.dot(prev_position, asset_returns))
