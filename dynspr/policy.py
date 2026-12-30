"""SmolVLA integration. All ML imports are local to the functions using them."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

from .memory import FrameIndex
from .recipes import SCAN_BLOCK_SIZE

ACTION_MODULES = (
    "model.action_in_proj",
    "model.action_out_proj",
    "model.action_time_mlp_in",
    "model.action_time_mlp_out",
)
EXPERT = "model.vlm_with_expert.lm_expert"


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_policy(checkpoint: Path, device: str):
    """Load a local LeRobot checkpoint without editing the original config."""
    import draccus
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    for key in ("type", "model_type"):
        tag = raw.pop(key, None)
        if tag is not None and str(tag).lower() != "smolvla":
            raise ValueError(f"Unexpected SmolVLA {key}: {tag}")
    raw["device"] = device
    with draccus.config_type("json"):
        config = draccus.decode(SmolVLAConfig, raw)
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, local_files_only=True)
    policy.to(device)
    pre, post = make_pre_post_processors(
        policy.config,
        str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def save_policy(checkpoint: Path, policy, pre, post) -> None:
    checkpoint.mkdir(exist_ok=False, parents=True)
    policy.save_pretrained(checkpoint)
    pre.save_pretrained(checkpoint, config_filename="policy_preprocessor.json")
    post.save_pretrained(checkpoint, config_filename="policy_postprocessor.json")


def load_dataset(root: Path, repo_id: str, policy):
    from lerobot.configs.default import DatasetConfig
    from lerobot.datasets.factory import make_dataset

    cfg = SimpleNamespace(
        dataset=DatasetConfig(repo_id=repo_id, root=str(root), episodes=None),
        policy=policy.config,
        tolerance_s=1e-4,
        num_workers=0,
    )
    return make_dataset(cfg)


def frame_index(dataset) -> FrameIndex:
    metadata = dataset.hf_dataset.select_columns(["task_index", "episode_index"])

    def rows():
        for block in metadata.iter(batch_size=SCAN_BLOCK_SIZE):
            for task, episode in zip(block["task_index"], block["episode_index"], strict=True):
                yield int(task), int(episode)

    frames = FrameIndex.from_pairs(rows())
    if len(frames) != len(dataset):
        raise ValueError("The policy dataset and its metadata use different row counts")
    return frames


def read_transition(dataset, index: int):
    """Read the same action chunk the policy receives during training."""
    current, following = dataset[index], dataset[index + 1]
    return tuple(
        tensor.detach().cpu().reshape(-1).tolist()
        for tensor in (
            current["observation.state"],
            following["observation.state"],
            current["action"],
        )
    )


def configure_trainables(policy) -> list[str]:
    """Train the action expert and its four projections. Fail on a different layout."""
    named = dict(policy.named_parameters())
    required = {f"{module}.{key}" for module in ACTION_MODULES for key in ("weight", "bias")}
    expert = {name for name in named if name.startswith(EXPERT + ".")}
    if not required.issubset(named) or not expert:
        raise ValueError(
            "Expected the four SmolVLA action projections and the language model expert"
        )
    selected = required | expert
    for name, param in named.items():
        param.requires_grad_(name in selected)
    return sorted(selected)


def optimizer_for(policy):
    preset = policy.config.get_optimizer_preset()
    preset.lr = 1e-6
    return preset.build([p for p in policy.parameters() if p.requires_grad])


def align_language_mask(batch: dict) -> None:
    """Normalize the optional attention mask to the tokenizer's output length."""
    tokens = batch.get("observation.language.tokens")
    key = "observation.language.attention_mask"
    mask = batch.get(key)
    if tokens is None or mask is None:
        return
    if mask.ndim != 2 or tokens.ndim != 2 or tokens.shape[0] != mask.shape[0]:
        raise ValueError("Expected batched text tokens and masks")
    width = tokens.shape[1]
    if mask.shape[1] > width:
        batch[key] = mask[:, :width]
    elif mask.shape[1] < width:
        padded = mask.new_zeros((mask.shape[0], width))
        padded[:, : mask.shape[1]] = mask
        batch[key] = padded


def mixed_loss(policy, preprocess, dataset, update):
    """Return the scalar objective and detached per-branch losses."""
    import torch
    from torch.utils.data import default_collate

    def loss(indices):
        batch = preprocess(default_collate([dataset[i] for i in indices]))
        align_language_mask(batch)
        objective, _ = policy.forward(batch)
        if objective.ndim or not torch.isfinite(objective).item():
            raise ValueError("Expected a finite scalar from SmolVLA.forward")
        return objective

    current = loss(update.current)
    replay = None if update.replay is None else loss((update.replay,))
    total = current if replay is None else current + 0.25 * replay
    if not torch.isfinite(total).item():
        raise ValueError("Non-finite combined loss")
    return total, current.item(), None if replay is None else replay.item()
