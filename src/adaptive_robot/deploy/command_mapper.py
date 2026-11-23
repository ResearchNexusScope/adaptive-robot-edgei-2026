"""Map the network's continuous output to discrete Beetlebot commands.

Paper Eq. 18::

    u = left    if y < alpha
    u = forward if alpha <= y < beta
    u = right   if y >= beta
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ..config import COMMANDS


@dataclass(frozen=True)
class CommandMapper:
    alpha: float = 0.40
    beta: float = 0.60

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha < self.beta <= 1.0:
            raise ValueError("require 0 <= alpha < beta <= 1")

    def map(self, y: float) -> str:
        """Return one of ``left``, ``forward``, ``right``."""

        value = float(y)
        if value < self.alpha:
            return COMMANDS[0]
        if value >= self.beta:
            return COMMANDS[2]
        return COMMANDS[1]

    def steering(self, y: float) -> float:
        """Continuous steering correction in [-1, 1] for smooth actuation."""

        value = float(y)
        mid = (self.alpha + self.beta) / 2.0
        half = (self.beta - self.alpha) / 2.0
        return max(-1.0, min(1.0, (value - mid) / half))

    def as_dict(self) -> Dict[str, float]:
        return {"alpha": self.alpha, "beta": self.beta}
