"""Paired LIBERO-Object rollouts for frozen SmolVLA checkpoints."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from .metrics import final_success, from_episodes
from .policy import load_policy, set_seed

CAMERAS = {"agentview_image": "image", "robot0_eye_in_hand_image": "image2"}
EPISODE_FIELDS = ("after_task", "task", "initial_state", "seed", "success", "steps")


def episode_result(success: Sequence, done: Sequence) -> tuple[int, int]:
    """Stop at the first terminal flag, even if an environment auto-resets."""
    if len(success) != len(done):
        raise ValueError("Inconsistent lengths for terminal and success flags")
    for i, terminal in enumerate(done):
        if terminal:
            return int(any(success[: i + 1])), i + 1
    raise ValueError("Incomplete rollout: no terminal flag")


def episode(
    suite,
    task,
    initial,
    seed,
    policy,
    pre,
    post,
    env_pre,
    env_post,
    *,
    suite_name="libero_object",
):
    import gymnasium as gym
    from lerobot.envs.libero import LiberoEnv
    from lerobot.scripts.lerobot_eval import rollout

    def factory():
        return LiberoEnv(
            task_suite=suite,
            task_id=task,
            task_suite_name=suite_name,
            obs_type="pixels_agent_pos",
            episode_index=initial,
            init_states=True,
            n_envs=1,
            camera_name_mapping=CAMERAS,
        )

    set_seed(seed)
    # LeRobot 0.5.1 reads terminal success from final_info. Gymnasium's
    # default next-step autoreset does not place the flag there.
    env = gym.vector.SyncVectorEnv([factory], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    try:
        if env.envs[0].unwrapped.init_state_id != initial:
            raise ValueError("LIBERO did not select the requested initial state")
        result = rollout(
            env=env,
            policy=policy,
            env_preprocessor=env_pre,
            env_postprocessor=env_post,
            preprocessor=pre,
            postprocessor=post,
            seeds=[seed],
        )
        return episode_result(result["success"][0].tolist(), result["done"][0].tolist())
    finally:
        env.close()


def evaluate(
    checkpoints: Path,
    out: Path,
    states: tuple[int, ...],
    seed: int,
    device: str,
    *,
    final_only: bool = False,
    suite_name: str = "libero_object",
) -> dict[str, float]:
    from lerobot.envs.factory import make_env_config, make_env_pre_post_processors
    from lerobot.envs.libero import get_task_init_states
    from libero.libero import benchmark

    if suite_name not in {"libero_object", "libero_spatial"}:
        raise ValueError("Choose the Object or Spatial suite")
    suite = benchmark.get_benchmark_dict()[suite_name]()
    if not states or min(states) < 0 or len(set(states)) != len(states):
        raise ValueError("Provide a nonempty list of distinct initial state IDs")
    stages = (9,) if final_only else tuple(range(10))
    paths = [checkpoints / f"after_task{i}" / "pretrained_model" for i in stages]
    for path in paths:
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing policy weights under {path}")
    for task in range(10):
        if max(states) >= len(get_task_init_states(suite, task)):
            raise ValueError(f"Initial state outside the valid range for task {task}")
    if seed < 0 or seed + 10 * len(states) > 2**32:
        raise ValueError("Evaluation seed out of range")

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (out / "episodes.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for stage, path in zip(stages, paths, strict=True):
            policy, pre, post = load_policy(path, device)
            policy.eval()
            for task in range(stage + 1):
                cfg = make_env_config(
                    "libero", task=suite_name, task_ids=[task], camera_name_mapping=CAMERAS
                )
                env_pre, env_post = make_env_pre_post_processors(cfg, policy.config)
                for position, initial in enumerate(states):
                    # Seed depends on the cell's task and the fixed panel, never on the method.
                    eval_seed = seed + task * len(states) + position
                    success, steps = episode(
                        suite,
                        task,
                        initial,
                        eval_seed,
                        policy,
                        pre,
                        post,
                        env_pre,
                        env_post,
                        suite_name=suite_name,
                    )
                    row = dict(
                        zip(
                            EPISODE_FIELDS,
                            (stage, task, initial, eval_seed, success, steps),
                            strict=True,
                        )
                    )
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
            del pre, post, env_pre, env_post, policy
    return final_success(rows) if final_only else from_episodes(rows)
