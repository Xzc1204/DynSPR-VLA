"""Continual-learning summaries from evaluation returns in percent."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import fmean


def retention(matrix: Mapping[tuple[int, int], float]) -> dict[str, float]:
    """Summarize (training stage, evaluation task) -> success percentage.

    The lower triangle, including the diagonal, must be complete. Scores for
    unseen tasks never enter the forgetting calculation.
    """
    if not matrix:
        raise ValueError("Empty evaluation matrix")
    n = max(stage for stage, _ in matrix) + 1
    if n < 2:
        raise ValueError("Retention requires at least two tasks")
    for (stage, task), value in matrix.items():
        if not (0 <= task <= stage < n and 0 <= value <= 100):
            raise ValueError(f"Invalid evaluation cell {(stage, task)}")
    for stage in range(n):
        for task in range(stage + 1):
            if (stage, task) not in matrix:
                raise ValueError(f"Missing evaluation cell {(stage, task)}")
    final = [matrix[n - 1, task] for task in range(n)]
    drops, transfers = [], []
    for task in range(n - 1):
        # Equation (8) compares the final return with the best pre-final return.
        best = max(matrix[s, task] for s in range(task, n - 1))
        drops.append(best - final[task])
        transfers.append(final[task] - matrix[task, task])
    return {
        "final_seen_pct": fmean(final),
        "final_old_pct": fmean(final[:-1]),
        "forgetting_pp": fmean(drops),
        "backward_transfer_pp": fmean(transfers),
        "max_drop_pp": max(drops),
    }


def from_episodes(rows: Iterable[Mapping[str, object]]) -> dict[str, float]:
    """Require the same explicit initial states across checkpoints of a task."""
    cells = defaultdict(dict)
    panel = {}
    for row in rows:
        stage, task = int(row["after_task"]), int(row["task"])
        initial, seed = int(row["initial_state"]), int(row["seed"])
        value = float(row["success"])
        if value not in (0, 1) or not math.isfinite(value) or min(initial, seed) < 0:
            raise ValueError("Invalid episode label, initial state or seed")
        cell = cells[stage, task]
        if initial in cell:
            raise ValueError(f"Repeated initial state in cell {(stage, task)}")
        cell[initial] = (seed, value)
    means = {}
    for (stage, task), cell in cells.items():
        keys = {initial: item[0] for initial, item in cell.items()}
        if keys != panel.setdefault(task, keys):
            raise ValueError(f"Initial-state or seed mismatch for task {task}")
        means[stage, task] = 100 * fmean(item[1] for item in cell.values())
    return retention(means)


def final_success(rows: Iterable[Mapping[str, object]]) -> dict[str, float]:
    """Score a single terminal checkpoint, excluding metrics that need history."""
    cells = defaultdict(dict)
    final = None
    for row in rows:
        stage, task = int(row["after_task"]), int(row["task"])
        state, seed = int(row["initial_state"]), int(row["seed"])
        if final is None:
            final = stage
        success = float(row["success"])
        if stage != final or not 0 <= task <= final or min(state, seed) < 0:
            raise ValueError("Expected one final checkpoint and valid task and state IDs")
        if success not in (0, 1) or state in cells[task]:
            raise ValueError("Duplicate initial state or invalid success label")
        cells[task][state] = success
    if final is None or final < 1 or set(cells) != set(range(final + 1)):
        raise ValueError("Incomplete final checkpoint")
    scores = [100 * fmean(cells[task].values()) for task in range(final + 1)]
    return {"final_seen_pct": fmean(scores), "final_old_pct": fmean(scores[:-1])}
