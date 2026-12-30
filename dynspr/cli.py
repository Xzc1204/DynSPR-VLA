"""Command-line tools that require only the Python standard library."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path

from .memory import FrameIndex, ReadTransition
from .metrics import final_success, from_episodes
from .protocol import OBJECT10_TASKS
from .recipes import RECIPES, prepare
from .reference import PAPER_SHUFFLE_SEED


def task_order(value: str) -> tuple[int, ...]:
    try:
        ids = tuple(int(item) for item in value.split(","))
        if len(set(ids)) != 10 or len(ids) != 10 or min(ids) < 0:
            raise ValueError
        return ids
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected 10 distinct nonnegative dataset IDs"
        ) from exc


def add_schedule_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recipe", choices=RECIPES, default="dynspr")
    parser.add_argument(
        "--window",
        type=int,
        choices=(1, 3, 5, 7),
        default=3,
        help="PANR width for newly generated schedules",
    )
    parser.add_argument(
        "--steps-per-task",
        type=int,
        default=75,
        help="Updates per stage. Use 100 or more for 400 slots across four stages",
    )
    parser.add_argument("--budget", type=int, help="Total replay slots, default 200")
    parser.add_argument(
        "--replay-seed",
        type=int,
        default=PAPER_SHUFFLE_SEED,
        help="Random ER shuffle seed, independent of the training seed",
    )


def add_recipe_options(parser: argparse.ArgumentParser) -> None:
    add_schedule_options(parser)
    parser.add_argument(
        "--paper-indices",
        action="store_true",
        help="Use the original global row schedule on the unfiltered Object data",
    )
    parser.add_argument(
        "--task-order",
        type=task_order,
        default=OBJECT10_TASKS,
        help="Comma-separated dataset IDs in LIBERO-Object environment order",
    )


def _vector(text: str) -> tuple[float, ...]:
    values = json.loads(text)
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a nonempty JSON array")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in values):
        raise ValueError("Expected a flat array of finite numbers")
    return tuple(float(x) for x in values)


def read_table(path: Path) -> tuple[FrameIndex, ReadTransition]:
    """Read a small, decoded frame table. Preserve row order and original IDs."""
    rows, states, actions = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"task_index", "episode_index", "state", "action"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Missing columns: " + ", ".join(sorted(required - set(reader.fieldnames or [])))
            )
        for row in reader:
            try:
                rows.append((int(row["task_index"]), int(row["episode_index"])))
                state, action = _vector(row["state"]), _vector(row["action"])
                if states and (len(state) != len(states[0]) or len(action) != len(actions[0])):
                    raise ValueError("Vector size changed")
                states.append(state)
                actions.append(action)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid frame at CSV line {reader.line_num}: {exc}") from exc
    return FrameIndex.from_pairs(rows), lambda i: (states[i], states[i + 1], actions[i])


def demo_frames() -> tuple[FrameIndex, ReadTransition]:
    """Two procedural episodes per task. No network, ML runtime or dataset."""
    keys, states, actions = [], [], []
    for task, dataset_id in enumerate(OBJECT10_TASKS):
        for episode in range(2):
            for t in range(32):
                keys.append((dataset_id, 2 * task + episode))
                states.append((t / 31, task / 10, ((t * t + episode) % 17) / 17))
                actions.append(((t + 3 * task) % 7 / 7, 1.0 - episode))
    return FrameIndex.from_pairs(keys), lambda i: (states[i], states[i + 1], actions[i])


def metrics_from_file(path: Path, *, final_only: bool = False) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        summarize = final_success if final_only else from_episodes
        return summarize(csv.DictReader(f))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dynspr", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Plan replay on a synthetic task stream")
    add_schedule_options(demo)
    create = commands.add_parser("plan", help="Plan replay from a local frame CSV")
    create.add_argument("frames", type=Path)
    add_recipe_options(create)
    for sub in (demo, create):
        sub.add_argument(
            "--out", type=Path, required=sub is create, help="New output directory"
        )
    metrics = commands.add_parser("metrics", help="Check paired starts and compute retention")
    metrics.add_argument("episodes", type=Path)
    metrics.add_argument("--final-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "metrics":
            result = metrics_from_file(args.episodes, final_only=args.final_only)
        else:
            frames, read = demo_frames() if args.command == "demo" else read_table(args.frames)
            selected = prepare(
                frames,
                read,
                recipe=args.recipe,
                budget=args.budget,
                steps_per_task=args.steps_per_task,
                window=args.window,
                replay_seed=args.replay_seed,
                paper_indices=getattr(args, "paper_indices", False),
                task_order=getattr(args, "task_order", OBJECT10_TASKS),
            )
            if args.out:
                selected.save(args.out)
            result = selected.summary()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
