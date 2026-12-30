"""Optional SmolVLA training and LIBERO-Object evaluation on local assets."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path

from .cli import add_recipe_options
from .libero import evaluate
from .policy import (
    configure_trainables,
    frame_index,
    load_dataset,
    load_policy,
    mixed_loss,
    optimizer_for,
    read_transition,
    save_policy,
    set_seed,
)
from .recipes import prepare
from .reference import PAPER_SHUFFLE_SEED
from .stream import updates


def train(args) -> dict:
    set_seed(args.seed)
    model = args.checkpoint
    policy, pre, post = load_policy(model, args.device)
    dataset = load_dataset(args.dataset, args.repo_id, policy)
    frames = frame_index(dataset)
    replay = prepare(
        frames,
        lambda i: read_transition(dataset, i),
        recipe=args.recipe,
        budget=getattr(args, "budget", None),
        steps_per_task=getattr(args, "steps_per_task", 75),
        window=getattr(args, "window", 3),
        replay_seed=getattr(args, "replay_seed", PAPER_SHUFFLE_SEED),
        paper_indices=getattr(args, "paper_indices", False),
        task_order=args.task_order,
    )
    scheduled = updates(frames, replay.protocol, replay.slots)
    trainable = configure_trainables(policy)
    replay.save(args.out)
    with (args.out / "trainable.txt").open("x", encoding="utf-8") as f:
        f.write("\n".join(trainable) + "\n")
    with (args.out / "updates.jsonl").open("x", encoding="utf-8") as log:
        count = replay_count = 0
        for stage, batch_stream in groupby(scheduled, key=lambda item: item.stage):
            if stage:
                policy, pre, post = load_policy(model, args.device)
                if configure_trainables(policy) != trainable:
                    raise ValueError("Trainable parameter names changed between stages")
            policy.train()
            optimizer = optimizer_for(policy)
            for update in batch_stream:
                optimizer.zero_grad(set_to_none=True)
                total, current, old = mixed_loss(policy, pre, dataset, update)
                total.backward()
                optimizer.step()
                count += 1
                replay_count += int(old is not None)
                row = {
                    "stage": stage,
                    "step": update.step,
                    "current": update.current,
                    "replay": update.replay,
                    "current_loss": current,
                    "replay_loss": old,
                    "total_loss": total.item(),
                }
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                del total
            model = args.out / "checkpoints" / f"after_task{stage}" / "pretrained_model"
            save_policy(model, policy, pre, post)
            del policy, pre, post, optimizer
    expected = len(replay.protocol.task_order) * replay.protocol.steps_per_task
    if (count, replay_count) != (expected, replay.protocol.budget):
        raise ValueError("Completed updates do not match the replay plan")
    return {
        **replay.summary(),
        "updates": count,
        "seed": args.seed,
        "replay_updates": replay_count,
    }


def _state_list(raw: str) -> tuple[int, ...]:
    try:
        ids = tuple(int(token) for token in raw.split(","))
        if min(ids) < 0 or len(set(ids)) != len(ids):
            raise ValueError
        return ids
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected distinct nonnegative initial state IDs"
        ) from exc


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dynspr.smolvla", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser("train", help="Adapt a local SmolVLA policy over the ten tasks")
    fit.add_argument(
        "--checkpoint", type=Path, required=True, help="Base pretrained_model directory"
    )
    fit.add_argument("--dataset", type=Path, required=True, help="LeRobot dataset root")
    fit.add_argument("--repo-id", default="HuggingFaceVLA/libero")
    add_recipe_options(fit)
    test = commands.add_parser(
        "eval", help="Evaluate every seen task after each training stage"
    )
    test.add_argument(
        "--checkpoints", type=Path, required=True, help="Parent of after_task0..9"
    )
    test.add_argument(
        "--states", type=_state_list, required=True, help="Comma-separated LIBERO state IDs"
    )
    test.add_argument(
        "--final-only",
        action="store_true",
        help="Only after_task9, report success without forgetting or BWT",
    )
    test.add_argument(
        "--suite", choices=("libero_object", "libero_spatial"), default="libero_object"
    )
    for sub in (fit, test):
        sub.add_argument("--out", type=Path, required=True, help="New output directory")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32)")
    args.out = args.out.expanduser().resolve()
    if args.out.exists():
        parser.error(f"Use a new output path: {args.out}")
    inputs = ("dataset", "checkpoint") if args.action == "train" else ("checkpoints",)
    for name in inputs:
        path = getattr(args, name).expanduser().resolve()
        if not path.is_dir():
            parser.error(f"Missing input directory: {path}")
        if path in args.out.parents:
            parser.error("Choose an output directory outside the input directories")
        setattr(args, name, path)

    # Configure the CLI before importing any Hugging Face modules.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Select --device cpu or use a CUDA installation")
        if args.action == "train":
            result = train(args)
        else:
            result = evaluate(
                args.checkpoints,
                args.out,
                args.states,
                args.seed,
                args.device,
                final_only=args.final_only,
                suite_name=args.suite,
            )
            result.update(
                {
                    "suite": args.suite,
                    "states": list(args.states),
                    "seed": args.seed,
                    "final_only": args.final_only,
                }
            )
    except ImportError as exc:
        parser.error(f"Check the optional SmolVLA dependencies: {exc}")
    with (args.out / "result.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
