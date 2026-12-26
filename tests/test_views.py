"""Regression test for the Q08 miss: small objects got too few pixels in every view.

    python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import make_views, tile_boxes  # noqa: E402


class SmallObjectViews(unittest.TestCase):
    def test_small_object_is_large_enough_in_one_view(self):
        # A 60 px red square away from the centre of a 1920x1072 frame.
        frame = Image.new("RGB", (1920, 1072), "black")
        frame.paste((255, 0, 0), (300, 600, 360, 660))
        widest = 0
        for view in make_views(frame):
            red = view.resize((224, 224)).split()[0].point(lambda v: 255 if v > 127 else 0)
            box = red.getbbox()
            if box:
                widest = max(widest, box[2] - box[0])
        # The baseline's best view gave about 12 px.
        self.assertGreaterEqual(widest, 18)

    def test_tiles_cover_the_frame(self):
        for w, h in [(1920, 1072), (1072, 1920), (640, 480), (500, 500)]:
            covered = Image.new("L", (w, h), 0)
            for box in tile_boxes(w, h):
                covered.paste(255, box)
            self.assertEqual(covered.getextrema(), (255, 255), (w, h))


if __name__ == "__main__":
    unittest.main()
