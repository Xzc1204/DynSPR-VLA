"""Row schedules for the original LIBERO-Object ordering, with no example data."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from importlib.resources import files

from .memory import FrameIndex
from .protocol import OBJECT10_TASKS, Protocol
from .replay import Slot

PAPER_SHUFFLE_SEED = 20260520


def reference_slots(
    recipe: str = "dynspr", *, budget: int = 200, seed: int = PAPER_SHUFFLE_SEED
) -> tuple[Slot, ...]:
    """Read numerical settings. Preserve repeated rows in the random candidate pool."""
    if recipe not in {"dynspr", "random-er"}:
        raise ValueError("Reference schedules cover dynspr and random-er")
    if budget != 200 and (recipe != "random-er" or budget != 300):
        raise ValueError("Use 200 for PANR and 200 or 300 for Random ER")
    raw = files("dynspr").joinpath("object10_indices.json").read_text(encoding="utf-8")
    cfg = json.loads(raw)
    if cfg["format"] != 1 or tuple(cfg["task_order"]) != OBJECT10_TASKS:
        raise ValueError("Reference dataset order changed")
    rng = random.Random(seed)
    slots = []
    if [row["stage"] for row in cfg["stages"]] != [6, 7, 8, 9]:
        raise ValueError("Invalid reference stages")
    for item in cfg["stages"]:
        stage = item["stage"]
        pool = item["random_pool"]
        windows = item["panr"]
        if len(pool) != 100 or len(windows) != 50:
            raise ValueError("Incomplete reference schedule")
        if recipe == "random-er":
            rng.shuffle(pool)
            for index, task in pool[: budget // 4]:
                slots.append(Slot(stage, index, task, "", "", 0))
        else:
            anchors = {(i, t) for i, t, offset in windows if offset == 0}
            for index, task, offset in windows:
                anchor = index - offset
                if abs(offset) > 1 or (anchor, task) not in anchors:
                    raise ValueError("Invalid prototype reference")
                slots.append(Slot(stage, index, task, "", f"row_{anchor}", offset))
    if any(not 0 <= s.source < s.stage - 1 or s.index < 0 for s in slots):
        raise ValueError("Reference slots include an ineligible task or a negative index")
    return tuple(slots)


def check_indices(slots: tuple[Slot, ...], frames: FrameIndex, protocol: Protocol) -> None:
    """Enforce causality and verify original row alignment before decoding any images."""
    allowed = {s.number: s.old_tasks for s in protocol.stages}
    if Counter(s.stage for s in slots) != Counter(protocol.quotas):
        raise ValueError("The replay counts do not match the requested quotas")
    for slot in slots:
        if (
            slot.source not in allowed.get(slot.stage, ())
            or not 0 <= slot.index < len(frames)
            or frames.tasks[slot.index] != protocol.task_order[slot.source]
            or not frames.same_episode(slot.index, slot.index - slot.offset)
        ):
            raise ValueError(
                f"Replay index {slot.index} at stage {slot.stage} does not match "
                "the dataset task/episode. Check the original row order."
            )


def random_slots(frames: FrameIndex, protocol: Protocol, seed: int) -> tuple[Slot, ...]:
    """Uniform control on a new stream. Sample rows without replacement per stage."""
    rng = random.Random(seed)
    by_task = defaultdict(list)
    for index, dataset_id in enumerate(frames.tasks):
        by_task[dataset_id].append(index)
    result = []
    for stage in protocol.stages:
        pool = [
            (task, row)
            for task in stage.old_tasks
            for row in by_task[protocol.task_order[task]]
        ]
        quota = protocol.quotas[stage.number]
        if quota > len(pool):
            raise ValueError(f"Not enough distinct old rows at stage {stage.number}")
        for task, index in rng.sample(pool, quota):
            result.append(Slot(stage.number, index, task, "", "", 0))
    return tuple(result)


def schedule_hash(slots: tuple[Slot, ...]) -> str:
    """Hash the ordered training-stage / global-row pairs, including repetitions."""
    data = "".join(f"{slot.stage},{slot.index}\n" for slot in slots)
    return hashlib.sha256(data.encode("ascii")).hexdigest()
