"""Replay schedules. Dataset IDs and positions in the task stream are distinct."""

from __future__ import annotations

from dataclasses import dataclass

from .memory import PHASES

# Environment IDs 0..9 of LIBERO-Object in the original demonstration table.
OBJECT10_TASKS = (24, 23, 27, 29, 22, 21, 25, 20, 26, 28)


@dataclass(frozen=True)
class Stage:
    """One replay-enabled stage, using only prior tasks."""

    number: int
    old_tasks: tuple[int, ...]
    phase_priority: tuple[str, ...] = ()
    risk_tasks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.old_tasks or any(i < 0 or i >= self.number for i in self.old_tasks):
            raise ValueError("A replay stage requires strictly earlier source tasks")
        if not set(self.risk_tasks) <= set(self.old_tasks):
            raise ValueError("Risk tasks must be eligible for replay")
        if not set(self.phase_priority) <= set(PHASES):
            raise ValueError("Unknown phase")
        for values in (self.phase_priority, self.old_tasks, self.risk_tasks):
            if len(values) != len(set(values)):
                raise ValueError("Duplicate entry in stage specification")

    @property
    def buckets(self) -> tuple[tuple[int, str], ...]:
        phases = self.phase_priority + tuple(p for p in PHASES if p not in self.phase_priority)
        return tuple((task, phase) for phase in phases for task in self.old_tasks)


@dataclass(frozen=True)
class Protocol:
    task_order: tuple[int, ...]
    stages: tuple[Stage, ...]
    budget: int
    radius: int = 1
    repeat_cap: int = 5
    steps_per_task: int = 75

    def __post_init__(self) -> None:
        if len(self.task_order) < 2 or min(self.task_order) < 0:
            raise ValueError("Provide at least two dataset tasks")
        if len(set(self.task_order)) != len(self.task_order):
            raise ValueError("Dataset task IDs must be unique")
        numbers = [stage.number for stage in self.stages]
        if numbers != sorted(set(numbers)) or any(i >= len(self.task_order) for i in numbers):
            raise ValueError("Invalid, duplicate or unordered stage numbers")
        if self.radius < 0 or self.repeat_cap < 1 or self.steps_per_task < 1:
            raise ValueError("Invalid radius, repeat cap or training length")
        if not 0 <= self.budget <= len(numbers) * self.steps_per_task:
            raise ValueError("Budget must fit one replay sample per enabled update")

    @property
    def quotas(self) -> dict[int, int]:
        if not self.stages:
            return {}
        count, extra = divmod(self.budget, len(self.stages))
        return {stage.number: count + (i < extra) for i, stage in enumerate(self.stages)}


# Phase order and risk-task lists from the fixed Object-10 calibration.
# Stage s uses the profile computed after s-1, whose old tasks are 0..s-2.
_OBJECT_PROFILE = {
    2: (("other", "transport"), ()),
    3: (("transport", "grasp", "place", "other"), ()),
    4: (("transport", "grasp", "place", "other", "approach"), ()),
    5: (("other", "approach", "grasp", "place", "transport"), ()),
    6: (("transport", "other", "grasp", "place", "approach"), (0,)),
    7: (("other", "transport", "grasp", "place", "approach"), (0, 1, 4)),
    8: (("other", "place", "transport", "grasp"), (4, 6)),
    9: (("other", "transport", "place", "grasp", "approach"), (0, 1, 7)),
}


def object10(
    *,
    budget: int = 200,
    radius: int = 1,
    schedule: str = "late",
    steps: int = 75,
    task_order: tuple[int, ...] = OBJECT10_TASKS,
) -> Protocol:
    """Construct a fixed Object-10 protocol. Task IDs may be remapped in order."""
    if schedule not in {"late", "all"} or len(task_order) != 10:
        raise ValueError("Object-10 requires ten tasks and schedule 'late' or 'all'")
    start = 6 if schedule == "late" else 2
    stages = tuple(Stage(i, tuple(range(i - 1)), *_OBJECT_PROFILE[i]) for i in range(start, 10))
    return Protocol(tuple(task_order), stages, budget, radius=radius, steps_per_task=steps)
