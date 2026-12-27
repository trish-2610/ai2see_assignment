import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import REJECT_BELOW, make_answer  # noqa: E402

BEST = {"video_id": "V9", "time_s": 1.5, "score": 0.3}


class Rejection(unittest.TestCase):
    def test_weak_match_is_rejected_without_extra_fields(self):
        self.assertEqual(make_answer("a", BEST, REJECT_BELOW - 0.01),
                         {"id": "a", "status": "NOT_FOUND"})

    def test_strong_match_keeps_found_format(self):
        answer = make_answer("a", BEST, 0.9)
        self.assertEqual(set(answer), {"id", "status", "video_id", "time_s", "score"})
        self.assertEqual(answer["status"], "FOUND")


if __name__ == "__main__":
    unittest.main()
