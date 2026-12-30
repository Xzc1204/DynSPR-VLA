"""Exercise the complete orchestration with small, in-memory policy and simulator doubles."""

import csv
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dynspr import OBJECT10_TASKS, libero, smolvla
from dynspr.cli import demo_frames


class AdapterTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_training_schedule_and_checkpoint_chain(self):
        frames, read = demo_frames()
        args = SimpleNamespace(
            checkpoint=self.root / "base",
            dataset=self.root / "dataset",
            device="cpu",
            repo_id="test",
            task_order=OBJECT10_TASKS,
            seed=2,
            recipe="dynspr",
            out=self.root / "out",
        )
        objective = Mock()
        objective.item.return_value = 1.5
        optimizer = Mock()
        saved, loaded = [], []

        def load(path, device):
            loaded.append(path)
            return Mock(), None, None

        def losses(policy, pre, dataset, update):
            return objective, 1.0, None if update.replay is None else 2.0

        with patch.multiple(
            smolvla,
            set_seed=Mock(),
            load_policy=load,
            load_dataset=Mock(),
            frame_index=lambda ds: frames,
            read_transition=lambda ds, i: read(i),
            configure_trainables=lambda p: ["proj.weight"],
            optimizer_for=Mock(return_value=optimizer),
            mixed_loss=losses,
            save_policy=lambda path, *args: saved.append(path),
        ):
            summary = smolvla.train(args)
            self.assertEqual(smolvla.optimizer_for.call_count, 10)
        self.assertEqual(len(saved), 10)
        self.assertEqual(loaded, [args.checkpoint, *saved[:-1]])
        self.assertEqual(optimizer.step.call_count, 750)
        self.assertEqual(objective.backward.call_count, 750)
        self.assertEqual(summary["replay_updates"], 200)
        lines = (args.out / "updates.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        self.assertEqual(len(records), 750)
        self.assertTrue(all(r["replay"] is None for r in records[:450]))
        self.assertEqual(sum(r["replay"] is not None for r in records), 200)

    def test_evaluation_keeps_the_same_panel_for_all_ten_stages(self):
        for task in range(10):
            model = self.root / f"after_task{task}" / "pretrained_model"
            model.mkdir(parents=True)
            (model / "model.safetensors").touch()
        benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_object": object})
        modules = {
            "lerobot.envs.factory": SimpleNamespace(
                make_env_config=Mock(),
                make_env_pre_post_processors=lambda cfg, policy: (None, None),
            ),
            "lerobot.envs.libero": SimpleNamespace(
                get_task_init_states=lambda suite, task: range(4)
            ),
            "libero.libero": SimpleNamespace(benchmark=benchmark),
        }
        out = self.root / "eval"
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(
                patch.object(libero, "load_policy", return_value=(Mock(), None, None))
            )
            rollout = stack.enter_context(patch.object(libero, "episode", return_value=(1, 9)))
            with self.assertRaisesRegex(ValueError, "outside"):
                libero.evaluate(self.root, out, (0, 4), 17, "cpu")
            self.assertFalse(out.exists())
            result = libero.evaluate(self.root, out, (0, 3), 17, "cpu")
            self.assertEqual(rollout.call_count, 110)
            rollout.reset_mock()
            tail = libero.evaluate(
                self.root, self.root / "tail", (0, 3), 17, "cpu", final_only=True
            )
            self.assertEqual(rollout.call_count, 20)
            self.assertEqual(tail, {"final_seen_pct": 100, "final_old_pct": 100})
        self.assertEqual(result["final_seen_pct"], 100)
        with (out / "episodes.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 110)
        self.assertEqual({r["seed"] for r in rows if r["task"] == "0"}, {"17", "18"})
        self.assertEqual({r["initial_state"] for r in rows}, {"0", "3"})


if __name__ == "__main__":
    unittest.main()
