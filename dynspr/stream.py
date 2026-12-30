"""Model-independent update schedule for sequential policy adaptation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .memory import FrameIndex
from .protocol import Protocol
from .replay import Slot


@dataclass(frozen=True)
class Update:
    stage: int
    step: int
    current: tuple[int, ...]
    replay: int | None


def updates(
    frames: FrameIndex,
    protocol: Protocol,
    slots: Sequence[Slot],
    batch_size: int = 4,
) -> Iterator[Update]:
    """Cycle current-task rows and consume at most one old row per update."""
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    pools = {task: [] for task in protocol.task_order}
    for index, task in enumerate(frames.tasks):
        if task in pools:
            pools[task].append(index)
    if not all(pools.values()):
        raise ValueError("A task has no rows")
    available = {s.number: s.old_tasks for s in protocol.stages}
    replay = defaultdict(list)
    for slot in slots:
        if (
            slot.source not in available.get(slot.stage, ())
            or not 0 <= slot.index < len(frames)
            or frames.tasks[slot.index] != protocol.task_order[slot.source]
        ):
            raise ValueError("Invalid replay source for this task stream")
        replay[slot.stage].append(slot.index)
    if any(len(replay[stage]) != quota for stage, quota in protocol.quotas.items()):
        raise ValueError("Incomplete replay plan")
    for stage, task in enumerate(protocol.task_order):
        pool = pools[task]
        prior = replay[stage]
        for step in range(protocol.steps_per_task):
            start = step * batch_size
            new = tuple(pool[(start + i) % len(pool)] for i in range(batch_size))
            yield Update(stage, step, new, prior[step] if step < len(prior) else None)
