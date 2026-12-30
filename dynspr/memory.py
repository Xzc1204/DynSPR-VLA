"""Select transition prototypes while keeping the original dataset indices."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import index as integer

PHASES = ("approach", "grasp", "transport", "place", "other")
Vector = Sequence[float]
ReadTransition = Callable[[int], tuple[Vector, Vector, Vector]]


def phase_at(position: float) -> str:
    """Translate normalized transition rank into a temporal phase proxy."""
    if not 0 <= position <= 1:
        raise ValueError("Position must be in [0, 1]")
    for bound, label in zip((0.2, 0.4, 0.7, 0.9), PHASES[:-1], strict=True):
        if position < bound:
            return label
    return PHASES[-1]


def importance(before: Vector, after: Vector, action: Vector) -> float:
    """State change plus one tenth of the demonstrated action norm."""
    if not len(before) or len(before) != len(after) or not len(action):
        raise ValueError("Expected matching nonempty states and a nonempty action")
    value = math.dist(before, after) + 0.1 * math.hypot(*action)
    if not math.isfinite(value):
        raise ValueError("Non-finite observation or action")
    return value


@dataclass(frozen=True)
class FrameIndex:
    """Global row i is identified by its dataset task ID and episode ID."""

    tasks: tuple[int, ...]
    episodes: tuple[int, ...]

    def __post_init__(self) -> None:
        for field in ("tasks", "episodes"):
            raw = getattr(self, field)
            values = tuple(integer(value) for value in raw)
            if not values or min(values) < 0:
                raise ValueError(f"Invalid {field} column")
            object.__setattr__(self, field, values)
        if len(self.tasks) != len(self.episodes):
            raise ValueError("Metadata columns must have equal lengths")

    @classmethod
    def from_pairs(cls, rows: Iterable[tuple[int, int]]) -> FrameIndex:
        tasks, episodes = [], []
        for task, episode in rows:
            tasks.append(task)
            episodes.append(episode)
        return cls(tuple(tasks), tuple(episodes))

    def __len__(self) -> int:
        return len(self.tasks)

    def same_episode(self, i: int, j: int) -> bool:
        return (
            0 <= i < len(self)
            and 0 <= j < len(self)
            and self.tasks[i] == self.tasks[j]
            and self.episodes[i] == self.episodes[j]
        )

    def fingerprint(self) -> str:
        """Detect reordered, filtered or renumbered task/episode columns."""
        digest = hashlib.sha256()
        pack = struct.Struct("<QQ").pack
        for task, episode in zip(self.tasks, self.episodes, strict=True):
            digest.update(pack(task, episode))
        return digest.hexdigest()


@dataclass(frozen=True)
class Prototype:
    """An anchor in the demonstration dataset. Task is a stream position."""

    name: str
    task: int
    phase: str
    index: int
    frame: int
    importance: float
    policy_drift: float = 0.0
    demo_drift: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or self.phase not in PHASES:
            raise ValueError("Invalid prototype name or phase")
        if min(self.task, self.index, self.frame) < 0:
            raise ValueError("Prototype indices must be nonnegative")
        values = (self.importance, self.policy_drift, self.demo_drift)
        if any(v < 0 or not math.isfinite(v) for v in values):
            raise ValueError("Prototype scores must be finite and nonnegative")

    @property
    def score(self) -> float:
        return self.importance + 0.35 * self.policy_drift + 0.15 * self.demo_drift


def _candidates(
    frames: FrameIndex, task_ids: set[int], block_size: int | None
) -> dict[int, list[tuple[int, int, int, str]]]:
    # Scan metadata only. No video decoding is needed to choose positions.
    result = defaultdict(list)
    visited = set()

    def key(i: int) -> tuple[int, int]:
        return frames.tasks[i], frames.episodes[i]

    for (task, episode), group in groupby(range(len(frames)), key):
        if task not in task_ids:
            continue
        if (task, episode) in visited:
            raise ValueError(f"Non-contiguous episode {episode} of task {task}")
        visited.add((task, episode))
        # Every prototype requires a valid next state. The last frame can
        # still be a replay neighbor. Historical scans also cut at block edges.
        indices = list(group)[:-1]
        if block_size:
            indices = [i for i in indices if (i + 1) % block_size]
        denominator = max(1, len(indices) - 1)
        for rank, i in enumerate(indices):
            result[task].append((episode, rank, i, phase_at(rank / denominator)))
    return result


def build_memory(
    frames: FrameIndex,
    task_order: Sequence[int],
    read: ReadTransition,
    *,
    per_phase: int = 2,
    block_size: int | None = None,
) -> tuple[Prototype, ...]:
    """Read only selected transitions. read(i) returns (state_i, state_i+1, action_i)."""
    order = tuple(task_order)
    if not order or len(set(order)) != len(order):
        raise ValueError("Task order must contain distinct dataset IDs")
    if per_phase < 1 or (block_size is not None and block_size < 2):
        raise ValueError("Invalid memory size or metadata block size")
    candidates = _candidates(frames, set(order), block_size)
    memory = []
    for task, dataset_id in enumerate(order):
        rows = sorted(candidates[dataset_id])
        if not rows:
            raise ValueError(f"No usable transitions for dataset task {dataset_id}")
        selected = []
        for phase in PHASES:
            pool = [row for row in rows if row[-1] == phase]
            stride = max(1, len(pool) // per_phase)
            selected.extend(pool[::stride][:per_phase])
        # Fill sparse phase buckets in episode/frame order, without duplicates.
        quota = len(PHASES) * per_phase
        for row in rows:
            if len(selected) >= quota:
                break
            if row not in selected:
                selected.append(row)
        for number, (_, frame, i, phase) in enumerate(selected):
            memory.append(
                Prototype(
                    name=f"t{task:02d}_p{number:02d}",
                    task=task,
                    phase=phase,
                    index=i,
                    frame=frame,
                    importance=importance(*read(i)),
                )
            )
    return tuple(memory)
