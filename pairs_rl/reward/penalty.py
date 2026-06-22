"""PenaltyTerm interface + concrete penalty implementations.

A penalty is a small object that, given the env transition (TransitionContext),
returns a nonnegative scalar "violation" amount. RewardFunction aggregates each
penalty by subtracting term.weight * term(ctx) from the base reward, and the
per-term values are exposed unaggregated via info["reward_components"] so a
future Lagrangian / CMDP solver has access to the raw signals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TransitionContext:
    """All quantities a penalty might want, packed into one object."""

    prev_position: np.ndarray
    new_position: np.ndarray
    weights: np.ndarray
    position_signal: int
    asset_returns: np.ndarray
    pnl: float
    time_in_position: int


class PenaltyTerm(ABC):
    """Pluggable penalty: returns a *nonnegative* violation amount."""

    name: str = "penalty"
    weight: float = 1.0

    @abstractmethod
    def __call__(self, ctx: TransitionContext) -> float: ...


# ---------------------------------------------------------------------------
# Concrete penalties
# ---------------------------------------------------------------------------


class TransactionCostPenalty(PenaltyTerm):
    """Proportional transaction cost on per-step turnover.

    Turnover is the L1 change in the per-leg position:

        turnover = ||new_position - prev_position||_1

    The penalty value is rate * turnover. With rate = 0.001 (10 bps), a full
    flip of a 50/50 long-spread to a 50/50 short-spread (turnover = 2) costs
    20 bps total - 10 bps per leg, which matches the usual sell+buy accounting
    on each side.

    Note on units: under LogReturnReward the base reward is in log-return
    units; this penalty is in linear-return units. For the typical 10-50 bps
    range, log(1 - x) ~= -x so the two are interchangeable - but for very
    large costs you would want to use log(1 - rate * turnover) instead.
    """

    name: str = "transaction_cost"

    def __init__(self, rate: float = 0.001, weight: float = 1.0):
        self.rate = float(rate)
        self.weight = float(weight)

    def __call__(self, ctx: TransitionContext) -> float:
        turnover = float(np.sum(np.abs(ctx.new_position - ctx.prev_position)))
        return self.rate * turnover
