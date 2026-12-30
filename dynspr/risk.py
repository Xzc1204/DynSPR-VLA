"""Optional offline calibration for streams other than the fixed Object-10 preset."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean, pstdev

from .memory import PHASES, Vector
from .protocol import Stage


@dataclass(frozen=True)
class Probe:
    task: int
    phase: str
    reference: Vector
    current: Vector

    @property
    def drift(self) -> float:
        if not len(self.reference) or len(self.current) != len(self.reference):
            raise ValueError("Expected two equal-length action vectors")
        value = math.dist(self.current, self.reference)
        if not math.isfinite(value):
            raise ValueError("Non-finite action drift")
        return value


@dataclass(frozen=True)
class Profile:
    stage: Stage
    mean_drift: float
    mean_drop_pp: float


def profile(after_task: int, probes: Sequence[Probe], drops_pp: Mapping[int, float]) -> Profile:
    """Rank phases for the next task using an independent calibration run.

    Supply signed drops as success when learned minus success at this checkpoint.
    """
    old = tuple(range(after_task))
    if not old or set(drops_pp) != set(old) or {p.task for p in probes} != set(old):
        raise ValueError("Provide action probes and drops for each earlier task")
    if any(p.phase not in PHASES for p in probes):
        raise ValueError("Unknown phase")
    if not all(-100 <= drop <= 100 for drop in drops_pp.values()):
        raise ValueError("Drops must be in percentage points")
    drifts = [probe.drift for probe in probes]
    mean = fmean(drifts)
    hits = Counter(p.phase for p, d in zip(probes, drifts, strict=True) if d >= mean)
    phases = tuple(phase for phase, _ in hits.most_common())
    risky = tuple(task for task in old if drops_pp[task] >= 10)
    stage = Stage(after_task + 1, old, phases, risky)
    return Profile(stage, mean, fmean(drops_pp.values()))


def recommended_stages(profiles: Sequence[Profile]) -> tuple[Stage, ...]:
    """Apply the drift/drop diagnostic on calibration profiles, off the training path."""
    if not profiles:
        raise ValueError("No calibration profiles")
    ordered = sorted(profiles, key=lambda p: p.stage.number)
    if len({p.stage.number for p in ordered}) != len(ordered):
        raise ValueError("Duplicate calibration stage")
    means = [p.mean_drift for p in ordered]
    threshold = fmean(means) + 0.1 * pstdev(means)
    return tuple(p.stage for p in ordered if p.mean_drift >= threshold or p.mean_drop_pp >= 8)
