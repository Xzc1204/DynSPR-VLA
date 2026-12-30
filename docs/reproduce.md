# Reproducing DynSPR-VLA

[Project home](../README.md) · [Protocol and metrics](protocol.md) · [Paper](../paper/Beyond_Drift_PRICAI_2026.pdf)

## Choose an experiment

| Purpose | Recipe | Total old rows | Index source |
| --- | --- | ---: | --- |
| Object-10 PANR-w3 | `dynspr --paper-indices` | 200 | Ordered paper positions |
| Object-10 Random ER | `random-er --paper-indices` | 200 or 300 | Shuffled historical candidate pool |
| Current-task reference | `no-replay` | 0 | Current task only |
| New stream PANR-w3 | `dynspr` | 200 by default | Rebuild prototypes and neighborhoods |
| Uniform replay on a new stream | `random-er` | 200 or 300 | Eligible old rows |
| Timing comparison | `paired-late` or `paired-all` | 200 | Paired prefixes of a shared plan |

Each entry in the recipe column follows `--recipe`. Keep the task order, initial policy, rollout starts and evaluation seed fixed across methods.

## Check the paper without a model

```bash
python scripts/verify_paper.py
python -m unittest discover -s tests -v
```

The script checks the paper fingerprint, recomputes the seed means and population standard deviations, cross-checks repeated table entries, and verifies the replay schedules. [tables.json](../paper/tables.json) transcribes the final PDF. These are published results. The checks take no measurements of a trained policy.

```python
from dynspr import reference_slots, schedule_hash

plan = reference_slots("dynspr")
assert len(plan) == 200
assert len({slot.index for slot in plan}) == 142
print(schedule_hash(plan))
```

The fingerprint hashes the ordered UTF-8 lines `stage,row` including the final newline. The PANR sequence starts with `6,153969`. Its SHA-256 is `6d51468a11338768b621edf905fd1b79f3fdc52c50d4836fcb49eca4edfdf909`.

## Build a new plan

The standard-library demo writes to a new output directory. Use a different path for each run.

```bash
python -m dynspr demo --out outputs/demo
python -m dynspr demo --recipe random-er --budget 200 --replay-seed 0
python -m dynspr demo --recipe no-replay
```

For a small decoded dataset, supply a CSV with one row per frame. Keep each episode contiguous. Encode state and action as flat JSON arrays. For action chunks, flatten in time-major order.

```csv
task_index,episode_index,state,action
24,0,"[0.0, 0.1]","[0.2, -0.1]"
24,0,"[0.1, 0.2]","[0.2, 0.0]"
```

This excerpt illustrates the schema. The Object-10 scheduler needs all ten tasks and enough eligible neighbors to meet the budget.

```bash
python -m dynspr plan frames.csv --recipe dynspr --out outputs/plan
```

If the dataset is already numbered in environment order, add `--task-order 0,1,2,3,4,5,6,7,8,9`. For a custom stream length, see the [Python API example](protocol.md#custom-streams).

| Output | Contents |
| --- | --- |
| `plan.csv` | Ordered replay positions, source task, anchor and offset |
| `prototypes.json` | Prototypes computed from the input, empty when bypassed |
| `protocol.json` | Task order, budgets, eligible tasks, phase priorities |
| `summary.json` | Counts, unique rows, replay seed and two fingerprints |

## SmolVLA and LIBERO

Use Linux with Python 3.12, a compatible PyTorch/CUDA installation, and a working MuJoCo renderer. Install into a dedicated environment from the repository root. The [LeRobot 0.5.1 release](https://pypi.org/project/lerobot/0.5.1/) is the target for this public adapter.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-smolvla.txt
python -m unittest discover -s tests -p check_torch.py
python -m dynspr.smolvla train --help
python -m dynspr.smolvla eval --help
```

Prepare the following trusted local inputs before training. The CLI sets Hugging Face libraries to offline mode.

| Input | Requirement |
| --- | --- |
| [SmolVLA LIBERO checkpoint](https://huggingface.co/lerobot/smolvla_libero) | Local directory with `config.json`, `model.safetensors`, processor configs and associated state. Cache the tokenizer and any referenced vision–language assets. |
| [LIBERO demonstrations](https://huggingface.co/datasets/HuggingFaceVLA/libero) | LeRobot metadata, actions and images in the original global row order. Record the revision of your local snapshot. |
| [LIBERO environments](https://github.com/Lifelong-Robot-Learning/LIBERO) | Object suite, task descriptions, initialization states, simulator assets and a configured rendering backend. |

Set `MODEL_DIR` to the pretrained policy directory and `DATA_DIR` to the dataset directory. Check the task mapping in [protocol.md](protocol.md) before using the fixed row indices. A filtered or reordered dataset needs a new plan. The loader checks task and episode membership. The row checks do not certify image or action identity across dataset revisions.

### Train the main Object-10 comparison

```bash
python -m dynspr.smolvla train --checkpoint "$MODEL_DIR" --dataset "$DATA_DIR" \
  --recipe dynspr --paper-indices --seed 0 --out outputs/panr200

python -m dynspr.smolvla train --checkpoint "$MODEL_DIR" --dataset "$DATA_DIR" \
  --recipe random-er --paper-indices --budget 200 --seed 0 --out outputs/er200

python -m dynspr.smolvla train --checkpoint "$MODEL_DIR" --dataset "$DATA_DIR" \
  --recipe no-replay --seed 0 --out outputs/no_replay
```

Training saves ten checkpoints, the trainable parameter names and per-update losses. Reserve enough storage for the full sequence. The training seed sets Python, NumPy and PyTorch RNGs. For the budget grid the default pool shuffle seed is 20260520. For a rerun of a seeded Random ER condition, set `--replay-seed` separately. For example, use `--seed 1 --replay-seed 1` and a new output directory. The fixed PANR schedule is shared.

### Evaluate the full retention matrix

```bash
python -m dynspr.smolvla eval --checkpoints outputs/panr200/checkpoints \
  --states 0,1,2,3,4 --seed 0 --out outputs/eval_panr200
python -m dynspr metrics outputs/eval_panr200/episodes.csv
```

Repeat with the other checkpoint directories. The example uses five explicit starts for each of the 55 task–checkpoint pairs, yielding 275 episodes per method. The evaluation seed for each task and start is shared across checkpoints. Record the ordered list in comparisons. The simulator resets once per requested start and the reader stops at the first terminal flag.

### Evaluate final success only

```bash
python -m dynspr.smolvla eval --checkpoints outputs/panr200/checkpoints \
  --states 0,1,2,3,4 --seed 0 --final-only --out outputs/final_panr200
python -m dynspr metrics outputs/final_panr200/episodes.csv --final-only
```

This evaluates 10 tasks × 5 starts at the last checkpoint. Use `--suite libero_spatial` for a Spatial checkpoint sequence with the correct task order. Object-10 paper indices are specific to Object-10.

## Vary window size or exposure

Use the regenerated planner to compare an anchor alone and neighborhoods with three, five or seven transitions. To plan 400 slots over the same four stages, increase the stage length explicitly. The examples below create plans in memory.

```bash
python -m dynspr demo --window 1 --budget 200
python -m dynspr demo --window 5 --budget 200
python -m dynspr demo --window 7 --budget 200
python -m dynspr demo --budget 400 --steps-per-task 100
python -m dynspr demo --recipe random-er --budget 400 --steps-per-task 100
```

The same options apply to `plan` and `smolvla train`. An increased stage length changes the training budget. Track it in both methods. The width-five option uses the generic neighborhood selector. Table 2's constrained width-five variant adds separate coverage rules.

## Scope of the release

The runnable recipes cover the core 200-slot PANR comparison, Random ER at 200 and 300, and No Replay. The public adapter starts from the supplied base and trains through all ten stages. Historical experiments could reuse a matching prefix checkpoint. Keep the model revision, preprocessing, exposure budget and evaluation panel with any new results.

The [results file](../paper/tables.json) also records the constrained-window grid, 400-slot variants, Spatial summary and profiling measurements. The default trainer consumes one replay row per eligible update, so four 75-update stages allow up to 300 rows. It rejects a request for 400 rows under that schedule. An infeasible cell in Table 2 is stored as JSON `null`.
