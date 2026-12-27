import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import parse_temporal, temporal_candidates  # noqa: E402


class Temporal(unittest.TestCase):
    def test_parse_both_word_orders(self):
        self.assertEqual(parse_temporal("Show the bus, before the cyclist appears."),
                         ("Show the bus", "before", "the cyclist", False))
        self.assertEqual(parse_temporal("After bending over a bag, show the customer."),
                         ("the customer", "after", "bending over a bag", False))
        self.assertTrue(parse_temporal("A walker after the bus is gone.")[3])
        self.assertIsNone(parse_temporal("Find a red bicycle."))

    def test_target_must_be_on_the_right_side_of_the_anchor(self):
        frames = [{"video_id": "A", "time_s": t} for t in range(4)]
        target = [0.9, 0.1, 0.1, 0.5]      # best target frame is before the anchor
        anchor = [0.1, 0.8, 0.1, 0.1]
        self.assertEqual(temporal_candidates(frames, target, anchor, "after", False)[0], 3)
        self.assertEqual(temporal_candidates(frames, target, anchor, "before", False)[0], 0)


if __name__ == "__main__":
    unittest.main()
