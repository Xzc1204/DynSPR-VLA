"""Prototype neighborhood replay with global usage limits."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .memory import FrameIndex, Prototype
from .protocol import Protocol, Stage, object10


@dataclass(frozen=True)
class Slot:
    """One use of a demonstration row at a specific training stage."""

    stage: int
    index: int
    source: int
    phase: str
    anchor: str
    offset: int


def _anchor_key(anchor: Prototype, stage: Stage, counts: Counter) -> tuple:
    score = anchor.score
    score += 0.15 * (anchor.task in stage.risk_tasks)
    score += 0.10 * (anchor.phase in stage.phase_priority)
    return counts[anchor.name], -score, anchor.frame, anchor.index


def _lookup(
    frames: FrameIndex, memory: Sequence[Prototype], protocol: Protocol
) -> dict[str, Prototype]:
    anchors = {}
    for anchor in memory:
        if anchor.name in anchors:
            raise ValueError(f"Duplicate anchor {anchor.name}")
        if anchor.task >= len(protocol.task_order) or anchor.index >= len(frames):
            raise ValueError(f"Out-of-range anchor {anchor.name}")
        if frames.tasks[anchor.index] != protocol.task_order[anchor.task]:
            raise ValueError(f"Wrong dataset task for {anchor.name}")
        if not frames.same_episode(anchor.index, anchor.index + 1):
            raise ValueError(f"Missing successor for {anchor.name}")
        anchors[anchor.name] = anchor
    return anchors


def _select(frames: FrameIndex, memory: Sequence[Prototype], protocol: Protocol) -> list[Slot]:
    by_bucket = defaultdict(list)
    for anchor in _lookup(frames, memory, protocol).values():
        by_bucket[anchor.task, anchor.phase].append(anchor)

    anchor_uses, row_uses = Counter(), Counter()
    result = []
    for stage in protocol.stages:
        quota = protocol.quotas[stage.number]
        selected = []
        buckets = stage.buckets
        # A blocked bucket may become eligible again if another bucket changes
        # the use order. A complete empty pass means the state cannot change.
        while len(selected) < quota:
            before = len(selected)
            for bucket in buckets:
                candidates = (
                    p for p in by_bucket[bucket] if anchor_uses[p.name] < protocol.repeat_cap
                )
                anchor = min(
                    candidates, key=lambda p: _anchor_key(p, stage, anchor_uses), default=None
                )
                if anchor is None:
                    continue
                used = False
                for offset in range(-protocol.radius, protocol.radius + 1):
                    index = anchor.index + offset
                    if not frames.same_episode(anchor.index, index):
                        continue
                    if row_uses[index] >= protocol.repeat_cap:
                        continue
                    selected.append(
                        Slot(
                            stage.number, index, anchor.task, anchor.phase, anchor.name, offset
                        )
                    )
                    row_uses[index] += 1
                    used = True
                    if len(selected) == quota:
                        break
                if used:
                    anchor_uses[anchor.name] += 1
                if len(selected) == quota:
                    break
            if len(selected) == before:
                raise ValueError(
                    f"Replay budget infeasible at stage {stage.number}: "
                    f"filled {len(selected)} of {quota} slots"
                )
        result.extend(selected)
    return result


def validate_plan(
    slots: Iterable[Slot],
    frames: FrameIndex,
    memory: Sequence[Prototype],
    protocol: Protocol,
) -> None:
    """Reject mismatched plans before accessing any policy weights."""
    anchors = _lookup(frames, memory, protocol)
    allowed = {s.number: set(s.old_tasks) for s in protocol.stages}
    counts, uses = Counter(), Counter()
    previous = -1
    for slot in slots:
        if slot.stage < previous or slot.source not in allowed.get(slot.stage, ()):
            raise ValueError("Invalid stage ordering or ineligible replay source")
        previous = slot.stage
        a = anchors.get(slot.anchor)
        if a is None or (a.task, a.phase) != (slot.source, slot.phase):
            raise ValueError("Replay anchor does not match the prototype bank")
        if slot.index != a.index + slot.offset or abs(slot.offset) > protocol.radius:
            raise ValueError("Replay position is outside the anchor window")
        if not frames.same_episode(a.index, slot.index):
            raise ValueError("Replay window crossed a task or episode boundary")
        counts[slot.stage] += 1
        uses[slot.index] += 1
        if uses[slot.index] > protocol.repeat_cap:
            raise ValueError("Replay sample repeat cap exceeded")
    if counts != Counter(protocol.quotas):
        raise ValueError(f"Expected stage counts {protocol.quotas}, got {dict(counts)}")


def plan(
    frames: FrameIndex, memory: Sequence[Prototype], protocol: Protocol
) -> tuple[Slot, ...]:
    """Materialize the main recipe in the order consumed by the training loop."""
    slots = tuple(
        sorted(
            _select(frames, memory, protocol), key=lambda s: (s.stage, abs(s.offset), s.index)
        )
    )
    validate_plan(slots, frames, memory, protocol)
    return slots


def paired_plans(
    frames: FrameIndex,
    memory: Sequence[Prototype],
    *,
    task_order: tuple[int, ...] | None = None,
) -> dict[str, tuple[Slot, ...]]:
    """Compare two 200-slot schedules using prefixes of one 400-slot stream."""
    options = {} if task_order is None else {"task_order": task_order}
    pool = _select(frames, memory, object10(schedule="all", budget=400, **options))
    plans = {}
    for name in ("late", "all"):
        protocol = object10(schedule=name, **options)
        used, selected = Counter(), []
        limits = protocol.quotas
        for slot in pool:
            if used[slot.stage] < limits.get(slot.stage, 0):
                selected.append(slot)
                used[slot.stage] += 1
        validate_plan(selected, frames, memory, protocol)
        plans[name] = tuple(selected)
    return plans
