import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from dynspr.cli import demo_frames, main, read_table
from dynspr.libero import episode_result
from dynspr.metrics import from_episodes, retention
from dynspr.recipes import RECIPES, prepare
from dynspr.smolvla import main as model_cli


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        matrix = {
            (0, 0): 80,
            (1, 0): 90,
            (1, 1): 50,
            (2, 0): 70,
            (2, 1): 60,
            (2, 2): 80,
        }
        self.assertEqual(
            retention(matrix),
            {
                "final_seen_pct": 70,
                "final_old_pct": 65,
                "forgetting_pp": 5,
                "backward_transfer_pp": 0,
                "max_drop_pp": 20,
            },
        )
        with self.assertRaisesRegex(ValueError, "Missing"):
            retention({(0, 0): 90, (1, 1): 0})
        with self.assertRaises(ValueError):
            retention({(0, 0): 90, (1, 0): float("nan"), (1, 1): 0})

    @staticmethod
    def panel():
        return [
            dict(after_task=0, task=0, initial_state=3, seed=105, success=1),
            dict(after_task=1, task=0, initial_state=3, seed=105, success=0),
            dict(after_task=1, task=1, initial_state=2, seed=109, success=1),
        ]

    def test_paired_states(self):
        rows = self.panel()
        self.assertEqual(from_episodes(reversed(rows))["forgetting_pp"], 100)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            from_episodes([*rows, rows[0]])
        for field in ("initial_state", "seed", "success"):
            invalid = self.panel()
            invalid[1][field] = 42
            with self.assertRaises(ValueError):
                from_episodes(invalid)

    def test_auto_reset_is_excluded(self):
        self.assertEqual(episode_result([0, 0, 1], [0, 1, 1]), (0, 2))
        self.assertEqual(episode_result([1, 0, 0], [0, 1, 1]), (1, 2))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            episode_result([0, 1], [0, 0])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    @staticmethod
    def run_cli(*args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(list(map(str, args)))
        return json.loads(buf.getvalue())

    def test_demo_and_replay_files(self):
        for recipe in RECIPES:
            output = self.root / recipe
            result = self.run_cli("demo", "--recipe", recipe, "--out", output)
            self.assertEqual(result["replay_slots"], 0 if recipe == "no-replay" else 200)
            with (output / "plan.csv").open(encoding="utf-8", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), result["replay_slots"])
            self.assertEqual(
                result, json.loads((output / "summary.json").read_text(encoding="utf-8"))
            )
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                self.run_cli("demo", "--out", output)
            self.assertNotEqual(exc.exception.code, 0)

    def test_csv_roundtrip_with_remapped_ids(self):
        frames, read = demo_frames()
        expected = prepare(frames, read)
        ids = tuple(range(10))
        remap = dict(zip(expected.protocol.task_order, ids, strict=True))
        table = self.root / "frames.csv"
        with table.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["task_index", "episode_index", "state", "action"])
            for i in range(len(frames)):
                state, _, action = (
                    read(i) if i + 1 < len(frames) else (read(i - 1)[1], None, (0, 0))
                )
                writer.writerow(
                    [
                        remap[frames.tasks[i]],
                        frames.episodes[i],
                        json.dumps(state),
                        json.dumps(action),
                    ]
                )
        loaded, reader = read_table(table)
        self.assertEqual(prepare(loaded, reader, task_order=ids).slots, expected.slots)
        result = self.run_cli(
            "plan", table, "--task-order", ",".join(map(str, ids)), "--out", self.root / "new"
        )
        self.assertEqual(result["task_order"], list(ids))
        self.assertEqual(result["replay_slots"], 200)

    def test_invalid_csv(self):
        path = self.root / "input.csv"
        for sample in ("a,b,c", "task_index,episode_index,state,action\n1,0,[1],[NaN]"):
            path.write_text(sample, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_table(path)

    def test_metrics_csv(self):
        path = self.root / "episodes.csv"
        rows = EvaluationTests.panel()
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.assertEqual(self.run_cli("metrics", path)["final_seen_pct"], 50)

    def test_training_output_cannot_be_inside_an_input(self):
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            model_cli(
                [
                    "train",
                    "--checkpoint",
                    str(self.root),
                    "--dataset",
                    str(self.root),
                    "--out",
                    str(self.root / "new"),
                ]
            )
        self.assertIn("outside", err.getvalue())
        self.assertFalse((self.root / "new").exists())


if __name__ == "__main__":
    unittest.main()
