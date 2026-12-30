"""Build a verified replay plan from frame metadata and a transition reader."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .memory import FrameIndex, Prototype, ReadTransition, build_memory
from .protocol import OBJECT10_TASKS, Protocol, object10
from .reference import (
    PAPER_SHUFFLE_SEED,
    check_indices,
    random_slots,
    reference_slots,
    schedule_hash,
)
from .replay import Slot, paired_plans, plan, validate_plan

RECIPES = ("dynspr", "paired-late", "paired-all", "random-er", "no-replay")
SCAN_BLOCK_SIZE = 50_000


@dataclass(frozen=True)
class ReplayPlan:
    recipe: str
    protocol: Protocol
    memory: tuple[Prototype, ...]
    slots: tuple[Slot, ...]
    metadata_sha256: str
    paper_indices: bool = False
    replay_seed: int | None = None

    def summary(self) -> dict:
        uses = Counter(s.index for s in self.slots)
        return {
            "recipe": self.recipe,
            "paper_indices": self.paper_indices,
            "replay_seed": self.replay_seed,
            "schedule_sha256": schedule_hash(self.slots),
            "task_order": list(self.protocol.task_order),
            "updates_per_task": self.protocol.steps_per_task,
            "window": 2 * self.protocol.radius + 1 if self.recipe == "dynspr" else None,
            "prototypes": len(self.memory),
            "replay_slots": len(self.slots),
            "unique_rows": len(uses),
            "max_row_uses": max(uses.values(), default=0),
            "slots_per_stage": dict(sorted(Counter(s.stage for s in self.slots).items())),
            "metadata_sha256": self.metadata_sha256,
        }

    def save(self, output: Path) -> None:
        """Create a new output directory. Never copy raw observations or actions."""
        output.mkdir(parents=True, exist_ok=False)
        with (output / "plan.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[field.name for field in fields(Slot)])
            writer.writeheader()
            writer.writerows(asdict(s) for s in self.slots)
        for name, data in (
            ("summary", self.summary()),
            ("protocol", asdict(self.protocol)),
            ("prototypes", [asdict(a) for a in self.memory]),
        ):
            with (output / f"{name}.json").open("x", encoding="utf-8") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")


def prepare(
    frames: FrameIndex,
    read: ReadTransition,
    *,
    recipe: str = "dynspr",
    paper_indices: bool = False,
    replay_seed: int = PAPER_SHUFFLE_SEED,
    budget: int | None = None,
    steps_per_task: int = 75,
    window: int = 3,
    task_order: tuple[int, ...] = OBJECT10_TASKS,
) -> ReplayPlan:
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe}")
    if window not in (1, 3, 5, 7) or (recipe != "dynspr" and window != 3):
        raise ValueError("Window sizes 1, 3, 5 and 7 apply to the regenerated PANR recipe")
    if paper_indices and (steps_per_task != 75 or window != 3):
        raise ValueError("Use the fixed 75-step settings with paper indices")
    if paper_indices and tuple(task_order) != OBJECT10_TASKS:
        raise ValueError("Paper row indices require the original Object-10 order")
    if paper_indices and recipe not in {"dynspr", "random-er"}:
        raise ValueError("Paper row indices require dynspr or random-er")
    if budget is None:
        budget = 0 if recipe == "no-replay" else 200
    if budget != 200 and recipe in {"paired-all", "paired-late"}:
        raise ValueError("Paired schedule comparisons require 200 slots")
    if (recipe == "no-replay" and budget != 0) or (recipe != "no-replay" and budget <= 0):
        raise ValueError("Only no-replay accepts a zero budget")
    protocol = object10(
        task_order=task_order,
        schedule="all" if recipe == "paired-all" else "late",
        budget=budget,
        steps=steps_per_task,
        radius=window // 2,
    )
    if not set(task_order).issubset(frames.tasks):
        raise ValueError(
            "Dataset is missing a task. Check --task-order and the dataset metadata"
        )
    if paper_indices:
        memory = ()
        slots = reference_slots(recipe, budget=budget, seed=replay_seed)
    elif recipe == "random-er":
        memory = ()
        slots = random_slots(frames, protocol, replay_seed)
    elif recipe == "no-replay":
        memory, slots = (), ()
    else:
        memory = build_memory(frames, task_order, read, block_size=SCAN_BLOCK_SIZE)
        if recipe == "dynspr":
            slots = plan(frames, memory, protocol)
        else:
            slots = paired_plans(frames, memory, task_order=task_order)[recipe.split("-")[1]]
        validate_plan(slots, frames, memory, protocol)
    check_indices(slots, frames, protocol)
    return ReplayPlan(
        recipe,
        protocol,
        memory,
        slots,
        frames.fingerprint(),
        paper_indices,
        replay_seed if recipe == "random-er" else None,
    )
