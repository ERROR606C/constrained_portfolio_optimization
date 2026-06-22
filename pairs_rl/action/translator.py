"""ActionTranslator strategies.

Every translator converts an agent's raw action into the canonical
(position_signal, weights) pair the env uses. Each translator also exposes
the matching action_space so agents know what to emit.

Three implementations corresponding to the three training modes:
    StoppingOnlyTranslator : Discrete(3) -> {-1, 0, +1} ; weights fixed
    SizingOnlyTranslator   : Box(n_legs) -> weights     ; signal fixed (+1)
    CompositeTranslator    : Dict{stopping, sizing}     ; both

Implementations are intentionally tiny — they are decision-space adapters,
nothing more.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..spaces import Box, Discrete, Dict as DictSpace, Space


# discrete index -> position_signal
_STOPPING_INDEX_TO_SIGNAL = {0: -1, 1: 0, 2: +1}


class ActionTranslator(ABC):
    n_legs: int = 2

    @property
    @abstractmethod
    def action_space(self) -> Space: ...

    @abstractmethod
    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        """Return (position_signal, weights) for the env to apply."""


class StoppingOnlyTranslator(ActionTranslator):
    """Agent picks position_signal; weights are fixed (typ. hedge-ratio weights)."""

    def __init__(self, fixed_weights: tuple[float, ...] = (1.0, -1.0)):
        self._weights = np.array(fixed_weights, dtype=np.float32)
        self.n_legs = len(fixed_weights)

    @property
    def action_space(self) -> Space:
        return Discrete(3)

    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        idx = int(action)
        if idx not in _STOPPING_INDEX_TO_SIGNAL:
            raise ValueError(f"Stopping action must be in {{0,1,2}}, got {idx}")
        return _STOPPING_INDEX_TO_SIGNAL[idx], self._weights.copy()


class SizingOnlyTranslator(ActionTranslator):
    """Agent picks continuous weights; position_signal is fixed (+1 default).

    Useful for training a sizer in isolation: we pretend we're always in a
    long-spread position and just learn how to allocate.
    """

    def __init__(
        self,
        n_legs: int = 2,
        weight_low: float = -1.0,
        weight_high: float = 1.0,
        fixed_signal: int = 1,
    ):
        self.n_legs = n_legs
        self._low = weight_low
        self._high = weight_high
        self._signal = fixed_signal

    @property
    def action_space(self) -> Space:
        return Box.make(self._low, self._high, shape=(self.n_legs,))

    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        w = np.asarray(action, dtype=np.float32)
        if w.shape != (self.n_legs,):
            raise ValueError(f"Sizing action shape {w.shape} != ({self.n_legs},)")
        return self._signal, w


class DirectionalSizingTranslator(ActionTranslator):
    """Free-direction sizing (no forced hedge) with a clean exposure budget.

    This is the non-pairs-trading constraint family: the agent picks the legs
    freely. It emits a raw vector ``r in [-1, 1]^n`` from which two quantities
    are derived,

        direction  d = r / ||r||_1            (||d||_1 = 1; per-leg sign free)
        exposure   g = min(||r||_1, 1) * G    (gross budget in [0, G])

    and the weights are ``w = g * d`` so ``||w||_1 = g``. Two knobs select the
    three regimes:

        fully_deployed=True             -> ||w||_1 = G always   (constrained)
        fully_deployed=False, max_gross=1 -> ||w||_1 in [0, 1]  (partial)
        fully_deployed=False, max_gross=L -> ||w||_1 in [0, L]  (levered)

    The cash residual ``1 - ||w||_1`` (idle -> bank when >0, borrow when <0) is
    handled by the env's risk-free leg, not here. A degenerate ``r ~ 0`` means
    "flat" (all cash) for the partial/levered regimes; for the always-deployed
    constrained regime it falls back to a long-spread direction so the action is
    well defined.
    """

    def __init__(
        self,
        n_legs: int = 2,
        *,
        max_gross: float = 1.0,
        fully_deployed: bool = False,
        fixed_signal: int = 1,
        eps: float = 1e-6,
    ):
        self.n_legs = n_legs
        self._max_gross = float(max_gross)
        self._fully = bool(fully_deployed)
        self._signal = int(fixed_signal)
        self._eps = float(eps)
        if n_legs == 2:
            self._fallback = np.array([0.5, -0.5], dtype=np.float32)
        else:
            self._fallback = np.ones(n_legs, dtype=np.float32) / n_legs

    @property
    def action_space(self) -> Space:
        return Box.make(-1.0, 1.0, shape=(self.n_legs,))

    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        raw = np.asarray(action, dtype=np.float32).reshape(-1)
        if raw.shape != (self.n_legs,):
            raise ValueError(f"Sizing action shape {raw.shape} != ({self.n_legs},)")
        raw = np.clip(raw, -1.0, 1.0)
        l1 = float(np.sum(np.abs(raw)))
        if self._fully:
            # Always deployed at the gross budget; only the direction is free.
            d = self._fallback.copy() if l1 < self._eps else raw / l1
            w = (self._max_gross * d).astype(np.float32)
        elif l1 < self._eps:
            # Near-zero action -> flat (everything in the risk-free leg).
            w = np.zeros(self.n_legs, dtype=np.float32)
        else:
            d = raw / l1
            g = min(l1, 1.0) * self._max_gross
            w = (g * d).astype(np.float32)
        return self._signal, w



# --- Deprecated aliases -----------------------------------------------------
# The three free-weight constraint regimes are now thin wrappers over the
# unified DirectionalSizingTranslator. Kept so existing notebooks keep importing
# the old names; prefer DirectionalSizingTranslator(max_gross=, fully_deployed=).


class ConstrainedSizingTranslator(DirectionalSizingTranslator):
    """Deprecated: DirectionalSizingTranslator(max_gross=1, fully_deployed=True)."""

    def __init__(self, n_legs: int = 2, fixed_signal: int = 1, eps: float = 1e-6):
        super().__init__(n_legs=n_legs, max_gross=1.0, fully_deployed=True,
                         fixed_signal=fixed_signal, eps=eps)


class PartialDeploymentSizingTranslator(DirectionalSizingTranslator):
    """Deprecated: DirectionalSizingTranslator(max_gross=1, fully_deployed=False)."""

    def __init__(self, n_legs: int = 2, fixed_signal: int = 1, eps: float = 1e-6):
        super().__init__(n_legs=n_legs, max_gross=1.0, fully_deployed=False,
                         fixed_signal=fixed_signal, eps=eps)


class LeveredSizingTranslator(DirectionalSizingTranslator):
    """Deprecated: DirectionalSizingTranslator(max_gross=l_max, fully_deployed=False)."""

    def __init__(self, n_legs: int = 2, fixed_signal: int = 1, eps: float = 1e-6,
                 l_max: float = 10.0):
        super().__init__(n_legs=n_legs, max_gross=l_max, fully_deployed=False,
                         fixed_signal=fixed_signal, eps=eps)


class PolarSizingTranslator(ActionTranslator):
    """Free-direction sizing with direction and magnitude DECOUPLED.

    Same family as DirectionalSizingTranslator (the agent picks the legs freely,
    no forced hedge), but it fixes a redundancy in that translator's action map.
    DirectionalSizingTranslator reads both the direction *and* the gross size off
    one raw vector ``r`` via ``g = min(||r||_1, 1) * G``. Inside the L1 unit ball
    the map ``w = G*r`` is a clean bijection, but the entire region ``||r||_1 >= 1``
    (half the ``[-1,1]^2`` cube) saturates to the same full-deployment shell
    ``||w||_1 = G`` -- a 2-D region collapsing onto a 1-D set, many-to-one along
    every ray. That wastes action-space volume and biases sampling toward full
    deployment (the "size down / go flat" actions live only in the inner diamond).

    Here the two are separate controls. The agent emits ``[d_1, .., d_n, m]``:

        direction  d = (d_1..d_n) / ||(d_1..d_n)||_1     (||d||_1 = 1; sign free)
        magnitude  rho = (m + 1) / 2  in [0, 1]
        weights    w = rho * G * d   ->   ||w||_1 = rho * G  in [0, G]

    Every ``(d, m)`` maps to a distinct portfolio (no collapse shell), so
    "how much to deploy" is its own uniformly-explorable dimension. The direction
    is the L1-normalised raw vector -- this is the unit circle for ``n_legs=2`` in
    *seam-free Cartesian* form, so it avoids the wrap-around discontinuity that a
    raw angle theta in [0, 2pi] would inflict on a Gaussian policy, at the cost of
    only a benign radial redundancy (any positive scaling of ``(d_1..d_n)`` is the
    same direction) that does NOT bias deployment. We normalise in L1 (not L2) so
    the gross budget ``||w||_1`` matches the env's leverage cap exactly, comparable
    to the DirectionalSizingTranslator runs.

    Regimes mirror DirectionalSizingTranslator, selected by the same two knobs:

        fully_deployed=True               -> ||w||_1 = G always; magnitude dim is
                                             dropped (action shape (n_legs,)),
                                             direction-only (identical to the
                                             Directional 'constrained' regime but
                                             seam-free).
        fully_deployed=False, max_gross=1 -> ||w||_1 in [0, 1]   (polar partial)
        fully_deployed=False, max_gross=L -> ||w||_1 in [0, L]   (polar levered)

    A degenerate direction (``||d_raw||_1 ~ 0``) means "flat" for the partial /
    levered regimes (everything in the risk-free leg); for the always-deployed
    regime it falls back to a long-spread direction so the action stays defined.
    The cash residual ``1 - ||w||_1`` is handled by the env's risk-free leg.

    ``magnitude='log'`` swaps the linear magnitude map ``g = rho*G`` for a geometric
    one, ``g = min_gross * (G/min_gross)**rho``, so the magnitude control sets gross by
    *order of magnitude*. This is well-conditioned for any cap (constant relative
    sensitivity), unlike the linear map whose ``d(gross)/d(action)=G/2`` explodes with the
    leverage cap and makes high-L sizing nearly unlearnable.
    """

    def __init__(
        self,
        n_legs: int = 2,
        *,
        max_gross: float = 1.0,
        fully_deployed: bool = False,
        fixed_signal: int = 1,
        eps: float = 1e-6,
        magnitude: str = "linear",
        min_gross: float = 0.05,
    ):
        if magnitude not in ("linear", "log"):
            raise ValueError(f"magnitude must be 'linear' or 'log', got {magnitude!r}")
        self.n_legs = n_legs
        self._max_gross = float(max_gross)
        self._fully = bool(fully_deployed)
        self._signal = int(fixed_signal)
        self._eps = float(eps)
        self._magnitude = str(magnitude)
        self._min_gross = float(min_gross)
        if n_legs == 2:
            self._fallback = np.array([0.5, -0.5], dtype=np.float32)
        else:
            self._fallback = np.ones(n_legs, dtype=np.float32) / n_legs

    @property
    def action_space(self) -> Space:
        # direction dims (+1 magnitude dim unless always fully deployed)
        dim = self.n_legs if self._fully else self.n_legs + 1
        return Box.make(-1.0, 1.0, shape=(dim,))

    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        raw = np.asarray(action, dtype=np.float32).reshape(-1)
        expected = self.n_legs if self._fully else self.n_legs + 1
        if raw.shape != (expected,):
            raise ValueError(f"Polar action shape {raw.shape} != ({expected},)")
        raw = np.clip(raw, -1.0, 1.0)
        dir_raw = raw[: self.n_legs]
        l1 = float(np.sum(np.abs(dir_raw)))
        if self._fully:
            # Always deployed at the gross budget; only the direction is free.
            d = self._fallback.copy() if l1 < self._eps else dir_raw / l1
            w = (self._max_gross * d).astype(np.float32)
            return self._signal, w
        rho = (float(raw[self.n_legs]) + 1.0) / 2.0  # magnitude control -> [0, 1]
        if l1 < self._eps:
            # Near-zero direction -> flat (everything in cash).
            return self._signal, np.zeros(self.n_legs, dtype=np.float32)
        d = dir_raw / l1
        if self._magnitude == "log":
            # geometric: rho in [0,1] -> gross in [min_gross, max_gross], log-uniform.
            g = self._min_gross * (self._max_gross / self._min_gross) ** rho
        else:
            if rho < self._eps:
                return self._signal, np.zeros(self.n_legs, dtype=np.float32)
            g = rho * self._max_gross
        w = (g * d).astype(np.float32)
        return self._signal, w


class HedgedSizingTranslator(ActionTranslator):
    """Forced market-neutral (pairs) sizing driven by a single control.

    This implements the constraint model of the paper: the spread is
    ``s_t = x_t - beta*y_t`` and the position is *forced* into the hedged form

        w_t = h_t * [1, -beta]

    so the per-leg PnL collapses to ``h_t*(r_x - beta*r_y) = h_t*r_s`` and beta
    cancels into the hedge instead of being a free choice. The agent emits a
    single normalized control ``a in [-1, 1]`` (Box shape ``(1,)``) which the
    translator maps to ``h_t`` using the (estimated) hedge ratio:

        h_t = a * G / (1 + |beta|),    ||w_t||_1 = |a| * G  in  [0, G]

    where ``G`` is the gross budget (``max_gross``). The action space is the
    fixed box ``[-1, 1]`` for *every* beta -- the (1+|beta|) factor is absorbed
    here, so the agent never needs to observe beta. The same two knobs as
    DirectionalSizingTranslator select the regime:

        fully_deployed=True             -> ||w||_1 = G always (sign-only)
        fully_deployed=False, max_gross=1 -> ||w||_1 = |a| in [0, 1]
        fully_deployed=False, max_gross=L -> ||w||_1 = |a|*L in [0, L]

    The cash residual ``1 - ||w||_1`` (positive when under-deployed, negative
    when levered) is handled by the env's risk-free leg, not here.

    ``beta`` is the *estimated* hedge ratio (beta-hat) used to build the hedge.
    When ``track_market_beta`` is True (default) the env overwrites it on every
    reset() with the live market beta -- an *exact* (oracle) hedge, which is the
    clean baseline. Set it False and call ``set_beta`` with a rolling/Kalman
    estimate to study residual exposure from estimation error.
    """

    def __init__(
        self,
        beta: float = 1.0,
        *,
        max_gross: float = 1.0,
        fully_deployed: bool = False,
        fixed_signal: int = 1,
        eps: float = 1e-6,
        track_market_beta: bool = True,
    ):
        self.n_legs = 2
        self._max_gross = float(max_gross)
        self._fully = bool(fully_deployed)
        self._signal = int(fixed_signal)
        self._eps = float(eps)
        self.track_market_beta = bool(track_market_beta)
        self.set_beta(beta)

    def set_beta(self, beta: float) -> None:
        """Update the hedge ratio (called by the env when tracking market beta)."""
        self._beta = float(beta)
        self._denom = 1.0 + abs(self._beta)

    @property
    def beta(self) -> float:
        return self._beta

    @property
    def action_space(self) -> Space:
        return Box.make(-1.0, 1.0, shape=(1,))

    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape != (1,):
            raise ValueError(f"Hedged action shape {a.shape} != (1,)")
        a0 = float(np.clip(a[0], -1.0, 1.0))
        if self._fully:
            # Always fully deployed at the gross budget; only the sign is free.
            a_eff = np.sign(a0) if abs(a0) >= self._eps else 1.0
        else:
            a_eff = a0
        h = a_eff * self._max_gross / self._denom
        w = np.array([h, -self._beta * h], dtype=np.float32)
        return self._signal, w


class CompositeTranslator(ActionTranslator):
    """Agent picks both stopping and sizing as a Dict action."""

    def __init__(
        self,
        n_legs: int = 2,
        weight_low: float = -1.0,
        weight_high: float = 1.0,
    ):
        self.n_legs = n_legs
        self._stopping = StoppingOnlyTranslator(fixed_weights=tuple([0.0] * n_legs))
        self._sizing = SizingOnlyTranslator(
            n_legs=n_legs,
            weight_low=weight_low,
            weight_high=weight_high,
        )

    @property
    def action_space(self) -> Space:
        return DictSpace(
            spaces={
                "stopping": self._stopping.action_space,
                "sizing": self._sizing.action_space,
            }
        )

    def translate(self, action: Any) -> tuple[int, np.ndarray]:
        if not isinstance(action, dict):
            raise TypeError("CompositeTranslator expects a dict action")
        signal, _ = self._stopping.translate(action["stopping"])
        _, weights = self._sizing.translate(action["sizing"])
        return signal, weights
