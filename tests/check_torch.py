"""Optional CPU contract tests. No checkpoint, simulator or demonstration data needed."""

import unittest
from types import SimpleNamespace

import torch

from dynspr.policy import align_language_mask, mixed_loss, read_transition


class TensorTests(unittest.TestCase):
    def test_mask_alignment_in_both_directions(self):
        key = "observation.language.attention_mask"
        for width in (2, 6):
            data = {
                "observation.language.tokens": torch.tensor([[3, 4, 5]]),
                key: torch.ones((1, width), dtype=torch.bool),
            }
            align_language_mask(data)
            self.assertEqual(data[key].tolist(), [[True, True, width >= 3]])

    def test_action_chunk_is_flattened(self):
        frames = [
            {
                "observation.state": torch.tensor([0, 1]),
                "action": torch.arange(6).reshape(2, 3),
            },
            {"observation.state": torch.tensor([1, 0])},
        ]
        self.assertEqual(read_transition(frames, 0), ([0, 1], [1, 0], list(range(6))))

    def test_mixed_objective_and_gradients(self):
        data = [{"x": torch.tensor([value])} for value in (1.0, 3.0, 6.0)]
        parameter = torch.tensor(2.0, requires_grad=True)
        policy = SimpleNamespace(forward=lambda b: (parameter * b["x"].mean(), {}))
        for replay, expected, previous in ((2, 7.0, 12.0), (None, 4.0, None)):
            update = SimpleNamespace(current=(0, 1), replay=replay)
            loss, current, old = mixed_loss(policy, lambda x: x, data, update)
            self.assertEqual((loss.item(), current, old), (expected, 4.0, previous))
            (grad,) = torch.autograd.grad(loss, parameter)
            self.assertEqual(grad.item(), expected / 2.0)


if __name__ == "__main__":
    unittest.main()
