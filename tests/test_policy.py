import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from dynspr.policy import ACTION_MODULES, EXPERT, configure_trainables, frame_index


class PolicyTests(unittest.TestCase):
    def test_only_action_expert_and_projections_are_trainable(self):
        action = {
            f"{name}.{suffix}" for name in ACTION_MODULES for suffix in ("weight", "bias")
        }
        expert = {EXPERT + ".layers.0.attn.weight"}
        kept = {"model.state_proj.weight", "model.vlm_with_expert.vlm.layers.2.weight"}
        params = {name: Mock() for name in action | expert | kept}
        policy = SimpleNamespace(named_parameters=params.items)
        self.assertEqual(set(configure_trainables(policy)), action | expert)
        for name, value in params.items():
            value.requires_grad_.assert_called_once_with(name not in kept)
        del params["model.action_in_proj.weight"]
        with self.assertRaises(ValueError):
            configure_trainables(policy)

    def test_metadata_scan_preserves_indices(self):
        class Dataset:
            hf_dataset = Mock()

            def __len__(self):
                return 3

        table = Dataset.hf_dataset.select_columns.return_value
        table.iter.return_value = [
            {"task_index": [2, 2], "episode_index": [5, 5]},
            {"task_index": [3], "episode_index": [8]},
        ]
        frames = frame_index(Dataset())
        self.assertEqual(frames.tasks, (2, 2, 3))
        self.assertEqual(frames.episodes, (5, 5, 8))
        table.iter.return_value = []
        with self.assertRaises(ValueError):
            frame_index(Dataset())


if __name__ == "__main__":
    unittest.main()
