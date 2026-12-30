# Replay and evaluation protocol

[Project home](../README.md) · [Paper](../paper/Beyond_Drift_PRICAI_2026.pdf) · [Reproduction guide](reproduce.md)

## Index conventions

A row is a frame position in the original, unfiltered demonstration table. A **task ID** is the value of `task_index` in that table. A **stage** is a zero-based position in the order in which the policy learns tasks. The mapping from stages to IDs is explicit in `Protocol.task_order`.

| Stage and environment ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default dataset task ID | 24 | 23 | 27 | 29 | 22 | 21 | 25 | 20 | 26 | 28 |
| Default replay slots | 0 | 0 | 0 | 0 | 0 | 0 | 50 | 50 | 50 | 50 |

Training and replay read the same row numbers. Filtering the input or changing episode order changes those numbers. The metadata fingerprint covers the ordered pairs of task and episode IDs. A separate check of observation and action contents is needed if the underlying dataset changes.

## Reference and regenerated schedules

The [reference file](../dynspr/object10_indices.json) contains integer row settings for the original unfiltered Object-10 demonstration table. Its PANR rows are ordered triples of dataset row, source stage and signed offset. Subtract the offset from the dataset row to recover the anchor. The four sets of 50 positions contain 68 centers, 68 previous rows and 64 next rows. Each of the 200 positions matches the archived training order.

The Random ER reference uses an ordered candidate pool of 100 old-task row entries per enabled stage. The fixed budget comparison shuffles each pool in stage order with a shared Python random generator seeded with 20260520 and takes 50 or 75 entries. Repeated entries remain in the pool. Use a separate replay seed for seeded shuffles. The generic control for newly indexed streams draws without replacement within each stage from the currently eligible row set. Its candidate set differs from the historical pool.

The reference loader checks task IDs and the episode boundary of every selected neighbor. It skips prototype construction and exports the fixed positions directly. Its prototype count reports zero newly constructed prototypes. For new data, regenerate anchors and calibrate a new gate if the stream changes.

## Building the memory

1. A candidate at row `i` needs a successor at `i + 1` in the same task and episode. The Object-10 recipe scans metadata in blocks of 50,000 rows and excludes transitions crossing a block boundary.
2. Rank each episode's valid transitions in time order. For rank `r` and count `n`, use `r / max(1, n - 1)`. Cut points 0.2, 0.4, 0.7, and 0.9 define the five temporal proxies `approach`, `grasp`, `transport`, `place`, and `other`. The labels describe progress through an episode and require no contact annotations.
3. Within each task and phase, sort by episode ID and rank. Take two anchors starting at the first candidate, with stride `max(1, floor(count / 2))`. Fill sparse buckets from remaining transitions in episode order, up to ten anchors per task.
4. For each anchor, compute `importance = ||state[i+1] - state[i]||₂ + 0.1 ||action[i]||₂`. The SmolVLA adapter uses the flattened action chunk for this norm.

## Selecting neighborhoods

The fixed Object-10 schedule stores phase priorities and risk flags determined in a separate calibration run. At stage `s` it uses the profile after `s - 1`, where earlier tasks are `0` through `s - 2`. For example, stage 6 replays from tasks 0 through 4. A profile never uses evaluation results from the run being trained.

Visit phases in priority order, appending all remaining phases in their default order. Cycle over eligible tasks inside each phase. Within one task–phase bucket, prefer the least used anchor, then the highest score, earlier transition rank, and lower row index.

```text
score = importance + 0.35 × policy_drift + 0.15 × demo_drift
                   + 0.15 × risk_task    + 0.10 × priority_phase
```

The last two bonuses are constant within a bucket. The phase order matters when a stage stops partway through a cycle. The default memory builder initializes both optional anchor drift fields to zero. For custom experiments, populate those fields from an independent calibration stream before planning.

For the chosen anchor, try rows `i - 1`, `i`, `i + 1` in that order. Skip out-of-range rows, task or episode changes, and rows used five times. Count an anchor use once per accepted window. Both caps apply across the full stream. Raise an error if a full cycle fills no additional slots. The regenerated recipe sorts accepted slots by stage, absolute offset, and row index for consumption. The paired comparison preserves candidate order.

## Policy updates

| Setting | Value |
| --- | --- |
| Updates | 75 per stage, 750 total |
| Current batch | Four consecutive task rows, wrapping in dataset order |
| Replay batch | One row on each of the first eligible updates up to the stage quota |
| Loss | `current_loss + 0.25 × replay_loss` when a replay row is available |
| Trainable weights | Action expert, input/output action projections, and the two action-time projections |
| Optimizer | Policy preset with learning rate `1e-6`, reset at each stage |
| Stage transition | Save the adapted policy and processors, reload for the next task |

The implementation prepares a plan offline using indexed demonstrations. It requires random access to those demonstrations during replay. The exported plan contains indices and metadata only. Algorithm 1 in the paper describes selecting whole neighborhoods. The released numerical schedule preserves the exact transition order, including partial windows at boundaries. The regenerated planner also enforces the transition quota as it expands a neighborhood.

## Custom streams

This minimal example has two tasks and one enabled replay stage. All rows are generated in memory.

```python
from dynspr import FrameIndex, Protocol, Stage, build_memory, plan, updates

frames = FrameIndex.from_pairs([(30, 0)] * 12 + [(17, 1)] * 12)
protocol = Protocol(
    task_order=(30, 17),
    stages=(Stage(number=1, old_tasks=(0,)),),
    budget=3,
    steps_per_task=5,
)
memory = build_memory(frames, protocol.task_order, lambda i: ([i], [i + 1], [0.5]))
slots = plan(frames, memory, protocol)
stream = list(updates(frames, protocol, slots))
assert len(stream) == 10
assert sum(step.replay is not None for step in stream) == 3
```

For a different calibration stream, supply action vectors and success drops to `dynspr.risk.profile`. It ranks phases by the count of probes at or above mean action drift and flags tasks with a drop of at least 10 percentage points. `recommended_stages` selects stages with a mean drop of at least 8 points or drift at least the calibration mean plus 0.1 population standard deviations. Freeze that schedule before comparing training runs.

## Retention metrics

Use one row per episode with columns `after_task,task,initial_state,seed,success`. Success is binary. Evaluation uses the first terminal flag and records the number of steps. For each task, the initial state IDs and corresponding seeds must match across checkpoints. The reader rejects duplicate state IDs and requires the complete lower triangle up to the last supplied stage.

Let `S[i,j]` be success in percent on task `j` after stage `i` and `T` the last stage. Each task has equal weight.

| Output | Definition |
| --- | --- |
| `final_seen_pct` | Mean of `S[T,j]` for all seen tasks |
| `final_old_pct` | Mean of `S[T,j]` for `j < T` |
| `forgetting_pp` | Mean of `max(S[j:T,j]) - S[T,j]` for `j < T` |
| `backward_transfer_pp` | Mean of `S[T,j] - S[j,j]` for `j < T` |
| `max_drop_pp` | Largest drop from the pre-final peak among old tasks |

Equation (8) compares the final score to the best score from task acquisition through the **penultimate** checkpoint. The Python slice excludes stage `T`. A task that reaches its best score at the final checkpoint can contribute a negative drop. The `--final-only` mode reports only final seen and final old success.

The suffix `_pp` denotes percentage points. For a full Object-10 run, check for `result.json` after all ten stages and all 55 evaluation cells have finished.
