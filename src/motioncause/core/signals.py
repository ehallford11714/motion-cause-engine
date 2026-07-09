"""Motion / affect instruments driving the causal loop."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MotionSignals:
    """World-model instruments for face + limb motion."""

    valence: float = 0.0
    arousal: float = 0.35
    motion: float = 0.08
    emotion: str = "neutral"
    behavior: str = "assistant"
    intent: str = "inform"
    kinetic_energy: float = 0.0
    horizon: int = 1
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
