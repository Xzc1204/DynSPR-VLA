import unittest
from collections import Counter
from dataclasses import replace

from dynspr import (
    OBJECT10_TASKS,
    PHASES,
    FrameIndex,
    Protocol,
    Prototype,
    Stage,
    build_memory,
    object10,
    paired_plans,
    plan,
    updates,
    validate_plan,
)
from dynspr.cli import demo_frames
from dynspr.memory import importance, phase_at
from dynspr.recipes import prepare
from dynspr.risk import Probe, profile, recommended_stages


class MemoryTests(unittest.TestCase):
    def test_temporal_boundaries(self):
        self.assertEqual(tuple(map(phase_at, (0.0, 0.2, 0.4, 0.7, 0.9))), PHASES)
        self.assertEqual(phase_at(1.0), "other")
        with self.assertRaises(ValueError):
            phase_at(1.01)

    def test_transition_score(self):
        self.assertAlmostEqual(importance([0, 0], [3, 4], [6, 8]), 6.0)
        for bad in ([], [float("nan")], [1, 2]):
            with self.assertRaises(ValueError):
                importance([0], bad, [1])

    def test_scan_respects_global_row_numbers_and_block_edges(self):
        frames = FrameIndex.from_pairs([(7, 2)] * 3 + [(42, 9)] * 5 + [(7, 6)] * 2)
        seen = []

        def read(i):
            seen.append(i)
            return ([0], [1], [1])

        bank = build_memory(frames, [42, 7], read, block_size=5)
        self.assertEqual(sorted(seen), [0, 1, 3, 5, 6, 8])
        self.assertEqual([p.frame for p in bank if p.task == 0], [0, 1, 2])
        self.assertEqual({p.index for p in bank if p.task == 1}, {0, 1, 8})
        self.assertTrue(all(frames.same_episode(p.index, p.index + 1) for p in bank))

    def test_reject_disjoint_episode_fragments(self):
        frames = FrameIndex.from_pairs([(1, 1), (1, 2), (1, 1)])
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            build_memory(frames, [1], lambda _: self.fail("Unexpected transition read"))

    def test_index_fingerprint_tracks_reordering(self):
        rows = [(1, 0), (0, 0)]
        original = FrameIndex.from_pairs(rows)
        reordered = FrameIndex.from_pairs(reversed(rows))
        self.assertNotEqual(original.fingerprint(), reordered.fingerprint())
        self.assertFalse(original.same_episode(-1, 1))
        self.assertFalse(original.same_episode(0, 1))


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.frames, self.read = demo_frames()
        self.bank = build_memory(self.frames, OBJECT10_TASKS, self.read)
        self.protocol = object10()
        self.slots = plan(self.frames, self.bank, self.protocol)

    def test_default_recipe(self):
        self.assertEqual(len(self.bank), 100)
        self.assertEqual(len(self.slots), 200)
        self.assertEqual(Counter(s.stage for s in self.slots), {i: 50 for i in range(6, 10)})
        self.assertEqual(len({s.index for s in self.slots}), 142)
        anchors = {p.name: p for p in self.bank}
        for slot in self.slots:
            self.assertLess(slot.source, slot.stage - 1)
            self.assertTrue(self.frames.same_episode(anchors[slot.anchor].index, slot.index))
            self.assertIn(slot.offset, (-1, 0, 1))
        self.assertEqual(self.slots, plan(self.frames, self.bank[::-1], self.protocol))

    def test_paired_schedule_common_prefix(self):
        schedules = paired_plans(self.frames, self.bank)
        self.assertEqual(len(schedules["late"]), 200)
        self.assertEqual(len(schedules["all"]), 200)
        for stage in range(6, 10):
            late = [s for s in schedules["late"] if s.stage == stage]
            always = [s for s in schedules["all"] if s.stage == stage]
            self.assertEqual(len(late), 50)
            self.assertEqual(len(always), 25)
            self.assertEqual(late[:25], always)

    def test_reject_wrong_source_or_position(self):
        first = self.slots[0]
        for alternative in (
            replace(first, source=9),
            replace(first, index=first.index + 1),
            replace(first, anchor="invalid"),
            replace(first, stage=1),
        ):
            with self.assertRaises(ValueError):
                validate_plan(
                    (alternative, *self.slots[1:]), self.frames, self.bank, self.protocol
                )
        with self.assertRaises(ValueError):
            validate_plan(self.slots[1:], self.frames, self.bank, self.protocol)

    def test_boundaries_and_global_cap(self):
        frames = FrameIndex.from_pairs([(10, 0)] * 2 + [(10, 1)] * 2 + [(11, 2)] * 2)
        anchors = [Prototype("a", 0, "place", 2, 0, 1.0)]
        protocol = Protocol((10, 11), (Stage(1, (0,)),), budget=2, repeat_cap=1)
        slots = plan(frames, anchors, protocol)
        self.assertEqual([s.index for s in slots], [2, 3])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            plan(frames, anchors, replace(protocol, budget=3))
        with self.assertRaisesRegex(ValueError, "repeat"):
            validate_plan((slots[0], slots[0]), frames, anchors, protocol)

    def test_priority_and_tie_breaking(self):
        frames = FrameIndex.from_pairs([(10, 0)] * 8 + [(11, 1)] * 3)
        anchors = [
            Prototype("first", 0, "place", 1, 1, 1.0),
            Prototype("second", 0, "place", 2, 2, 0.5, policy_drift=2),
            Prototype("other", 0, "approach", 3, 3, 10.0),
        ]
        protocol = Protocol((10, 11), (Stage(1, (0,), ("place",)),), 1, radius=0)
        self.assertEqual(plan(frames, anchors, protocol)[0].anchor, "second")

    def test_invalid_schedule(self):
        for args in ({"budget": 301}, {"radius": -1}, {"task_order": (1,) * 10}):
            with self.assertRaises(ValueError):
                object10(**args)
        with self.assertRaises(ValueError):
            Stage(2, (1, 2))

    def test_no_replay_never_reads_prototypes(self):
        def forbidden(_):
            self.fail("Baseline must not read replay candidates")

        baseline = prepare(self.frames, forbidden, recipe="no-replay")
        stream = list(updates(self.frames, baseline.protocol, baseline.slots))
        self.assertEqual(len(stream), 750)
        self.assertTrue(all(u.replay is None for u in stream))

    def test_update_stream(self):
        stream = list(updates(self.frames, self.protocol, self.slots))
        self.assertEqual(len(stream), 750)
        self.assertEqual(
            [u.replay for u in stream if u.replay is not None], [s.index for s in self.slots]
        )
        self.assertEqual(stream[0].current, stream[16].current)
        self.assertEqual(stream[6 * 75 + 50].replay, None)
        for u in stream:
            self.assertEqual(len(u.current), 4)
            self.assertTrue(
                all(self.frames.tasks[i] == OBJECT10_TASKS[u.stage] for i in u.current)
            )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(updates(self.frames, self.protocol, self.slots[:-1]))


class CalibrationTests(unittest.TestCase):
    def test_risk_is_computed_from_prior_tasks(self):
        early = profile(1, [Probe(0, "place", [0], [1])], {0: 2})
        late = profile(
            2,
            [Probe(0, "approach", [1], [2]), Probe(1, "grasp", [0], [6])],
            {0: 6, 1: 12},
        )
        self.assertEqual(late.stage.risk_tasks, (1,))
        self.assertEqual(late.stage.phase_priority, ("grasp",))
        self.assertEqual(recommended_stages([late, early]), (late.stage,))
        with self.assertRaises(ValueError):
            profile(2, [Probe(0, "place", [1], [2])], {0: 1, 1: 1})


if __name__ == "__main__":
    unittest.main()
