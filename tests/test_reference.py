"""Check paper settings and baseline semantics without downloading data."""

import unittest
from collections import Counter
from dataclasses import replace

from dynspr import (
    OBJECT10_TASKS,
    FrameIndex,
    final_success,
    object10,
    reference_slots,
    retention,
    schedule_hash,
    updates,
)
from dynspr.cli import demo_frames
from dynspr.recipes import prepare
from dynspr.reference import check_indices


class RecipeTests(unittest.TestCase):
    def test_released_indices_match_the_training_trace(self):
        slots = reference_slots()
        self.assertEqual(len(slots), 200)
        self.assertEqual(len({x.index for x in slots}), 142)
        self.assertEqual(Counter(x.stage for x in slots), {i: 50 for i in range(6, 10)})
        self.assertEqual(Counter(x.offset for x in slots), {-1: 68, 0: 68, 1: 64})
        self.assertEqual(
            schedule_hash(slots),
            "6d51468a11338768b621edf905fd1b79f3fdc52c50d4836fcb49eca4edfdf909",
        )

    def test_random_pool_prefix_and_seed(self):
        short = reference_slots("random-er")
        long = reference_slots("random-er", budget=300)
        self.assertEqual(len(long), 300)
        for i in range(6, 10):
            self.assertEqual(
                [x for x in short if x.stage == i], [x for x in long if x.stage == i][:50]
            )
        self.assertEqual(short, reference_slots("random-er", seed=20260520))
        self.assertNotEqual(short, reference_slots("random-er", seed=1))
        self.assertTrue(all(x.source < x.stage - 1 for x in long))

    def test_unsupported_reference_combinations_are_rejected(self):
        for name, budget in (("dynspr", 300), ("random-er", 400), ("paired-all", 200)):
            with self.assertRaises(ValueError):
                reference_slots(name, budget=budget)

    def test_public_plan_checks_real_row_boundaries(self):
        template = reference_slots()
        n = max(x.index for x in template) + 1
        tasks = [OBJECT10_TASKS[9]] * n
        for slot in template:
            tasks[slot.index] = OBJECT10_TASKS[slot.source]
        episodes = [0] * n
        check_indices(template, FrameIndex(tasks, episodes), object10())
        neighbor = next(x for x in template if x.offset)
        episodes[neighbor.index] = 1
        with self.assertRaisesRegex(ValueError, "Replay index"):
            check_indices(template, FrameIndex(tasks, episodes), object10())

    def test_reshuffled_demo_cannot_use_original_indices(self):
        frames, read = demo_frames()
        with self.assertRaisesRegex(ValueError, "Replay index"):
            prepare(frames, read, paper_indices=True)
        with self.assertRaisesRegex(ValueError, "original"):
            prepare(frames, read, task_order=OBJECT10_TASKS[::-1], paper_indices=True)

    def test_generic_random_scheduler_and_no_replay(self):
        frames, _ = demo_frames()

        def no_decoding(i):
            self.fail(f"Unexpected decode of frame {i}")

        for budget in (200, 300):
            options = dict(recipe="random-er", replay_seed=3, budget=budget)
            output = prepare(frames, no_decoding, **options)
            self.assertEqual(len(output.slots), budget)
            self.assertEqual(output, prepare(frames, no_decoding, **options))
            self.assertTrue(all(x.source < x.stage - 1 for x in output.slots))
            seq = list(updates(frames, output.protocol, output.slots))
            self.assertEqual(sum(x.replay is not None for x in seq), budget)
        with self.assertRaises(ValueError):
            prepare(frames, no_decoding, recipe="no-replay", budget=200)
        with self.assertRaises(ValueError):
            prepare(frames, no_decoding, recipe="random-er", budget=400)

    def test_extending_the_budget_is_explicit(self):
        frames, read = demo_frames()
        for width in (1, 3, 5, 7):
            output = prepare(frames, read, window=width)
            self.assertTrue(all(abs(s.offset) <= width // 2 for s in output.slots))
            self.assertEqual(len(output.slots), 200)
        for name in ("dynspr", "random-er"):
            result = prepare(frames, read, recipe=name, budget=400, steps_per_task=100)
            self.assertEqual(result.protocol.quotas, dict.fromkeys(range(6, 10), 100))
            self.assertEqual(len(result.slots), 400)
        with self.assertRaises(ValueError):
            prepare(frames, read, paper_indices=True, steps_per_task=100)

    def test_future_source_is_blocked(self):
        template = reference_slots()
        bad = (replace(template[0], source=7), *template[1:])
        with self.assertRaises(ValueError):
            check_indices(bad, demo_frames()[0], object10())


class ScoreTests(unittest.TestCase):
    def test_forgetting_excludes_final_from_best(self):
        result = retention({(0, 0): 60.0, (1, 0): 80.0, (1, 1): 100.0})
        self.assertEqual(result["forgetting_pp"], -20.0)
        self.assertEqual(result["backward_transfer_pp"], 20.0)

    def test_terminal_scores_never_infer_history(self):
        rows = [
            dict(after_task=1, task=i, initial_state=0, seed=i, success=i) for i in range(2)
        ]
        self.assertEqual(final_success(rows), {"final_seen_pct": 50, "final_old_pct": 0})
        for bad in (rows[:1], rows + rows, rows + [dict(rows[0], after_task=0)]):
            with self.assertRaises(ValueError):
                final_success(bad)
