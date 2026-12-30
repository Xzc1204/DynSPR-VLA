# DynSPR-VLA

**Beyond Drift: Retention-Aware Prototype Neighborhood Replay for Continual VLA Adaptation**

Zicheng Xu · Yifan Zhang

[PRICAI 2026 · Paper 571](https://2026.pricai.org/program/paper-sessions) · [Paper PDF](paper/Beyond_Drift_PRICAI_2026.pdf) · [Reproduction guide](docs/reproduce.md) · [Results](paper/tables.json) · [BibTeX](paper/citation.bib) · [MIT License](LICENSE)

When a robot learns a new task, which moments from earlier tasks should it revisit? **DynSPR-VLA** uses action drift to decide *when* to replay. Prototype-anchored neighborhood replay (**PANR**) chooses *what* to replay. The policy revisits short segments from earlier demonstrations and keeps its original architecture at deployment.

![DynSPR-VLA pipeline from retention-risk estimation and prototype memory through neighborhood replay to policy adaptation](paper/overview.png)

## Start here

With Git and Python 3.10 or newer, clone the repository and run the checks. The planner and paper checks use the standard library.

```bash
git clone https://github.com/Xzc1204/DynSPR-VLA.git
cd DynSPR-VLA
python -m pip install -r requirements.txt
python -m dynspr demo
python scripts/verify_paper.py
python -m unittest discover -s tests -v
```

The demo constructs a synthetic ten-task stream. The paper check independently verifies the supplied PDF, arithmetic across the reported tables, and ordered replay indices. Neither command needs a checkpoint or a GPU.

| Goal | Entry point |
| --- | --- |
| Inspect the 200 replay positions used for Object-10 | [Reference schedule](dynspr/object10_indices.json) · [Python loader](dynspr/reference.py) |
| Build a schedule from a different demonstration table | [CSV format and planner](docs/reproduce.md#build-a-new-plan) |
| Train SmolVLA and evaluate a checkpoint sequence | [Linux setup and commands](docs/reproduce.md#smolvla-and-libero) |
| Understand phase coverage, risk and forgetting | [Protocol](docs/protocol.md) |
| Compare paper results without training | [Tables 1–7](paper/tables.json) · [Offline checks](scripts/verify_paper.py) |

## Results on LIBERO-Object

At **200 replay transitions**, PANR-w3 improves final seen-task success by **4.0 percentage points** over Random ER in the full-matrix comparison. It reduces mean forgetting by **8.9 points** relative to that baseline. No Replay has the lowest mean forgetting in this run and lower final success.

| Method · Table 3 | Final seen ↑ | Final old ↑ | Forgetting ↓ | Backward transfer ↑ | Max drop ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| No Replay | 70.0% | 73.3% | **11.1 pp** | **0.0 pp** | 80.0 pp |
| Random ER-b200 | 76.0% | 75.6% | 22.2 pp | −20.0 pp | 80.0 pp |
| PANR-w3-b200 | **80.0%** | **80.0%** | 13.3 pp | −8.9 pp | **60.0 pp** |

The separate four-seed experiment reports final seen-task success. Values below are means and population standard deviations.

| Method · Table 4 | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| PANR-w3-b200 | 80 | 76 | 72 | 76 | **76.0 ± 2.83%** |
| Random ER-b200 | 76 | 74 | 64 | 72 | 71.5 ± 4.56% |
| Random ER-b300 | 80 | 72 | 70 | 64 | 71.5 ± 5.72% |

The gain depends on the task stream and budget. In the auxiliary LIBERO-Spatial check, PANR-w3-b200 and No Replay both reach **75.0 ± 2.6%**. On Object-10, Random ER at budget 300 also reaches 80% in the single-run grid.

![Paper Figure 2 comparing budgets, retention and four-seed final success on Object and Spatial](paper/results.png)

## How replay works

1. **Measure retention risk.** Compare policy responses at earlier prototypes. The reference protocol fixes the enabled stages before replay training.
2. **Select neighborhoods.** Cycle through eligible task and phase buckets. A width-three window uses an anchor and its immediate neighbors within the same episode.
3. **Count every replayed transition.** The 200-slot Object-10 schedule uses 142 distinct rows across stages 6–9. Repeats consume budget.
4. **Update the policy.** Use four current rows and, on scheduled updates, one replay row with loss weight 0.25. The backbone stays frozen.

The prototype index stores compact metadata. Training still needs access to the original demonstrations. The [reproduction guide](docs/reproduce.md) separates the archived row order from scheduling on a new dataset.

## Citation

```bibtex
@inproceedings{xu2026beyonddrift,
  title     = {Beyond Drift: Retention-Aware Prototype Neighborhood Replay for Continual {VLA} Adaptation},
  author    = {Xu, Zicheng and Zhang, Yifan},
  booktitle = {Pacific Rim International Conference on Artificial Intelligence (PRICAI)},
  year      = {2026}
}
```

## License

The code and software documentation are available under the [MIT License](LICENSE). The paper and figures retain their original rights. See [NOTICE.md](NOTICE.md) for third-party assets.

## Acknowledgments

This project builds on [LeRobot](https://github.com/huggingface/lerobot), [SmolVLA](https://huggingface.co/lerobot/smolvla_libero) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
