"""The cached verifier path must give the same result as BLIP's own forward pass."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipConfig, BlipForImageTextRetrieval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import match_probability  # noqa: E402


class Batch(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        return self


class Processor:
    """Tiny stand-in for BlipProcessor so the test needs no download."""

    def __call__(self, images=None, text=None, **kwargs):
        out = Batch()
        if images is not None:
            out["pixel_values"] = torch.stack(
                [torch.full((3, 32, 32), im.getpixel((0, 0))[0] / 255) for im in images])
        if text is not None:
            out["input_ids"] = torch.tensor([[1, 5, 9]] * len(text))
            out["attention_mask"] = torch.ones(len(text), 3, dtype=torch.long)
        return out


class Cache(unittest.TestCase):
    def test_cached_and_uncached_match_full_forward(self):
        small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                     num_attention_heads=4)
        config = BlipConfig(
            text_config=dict(small, vocab_size=100, encoder_hidden_size=32, is_decoder=True),
            vision_config=dict(small, image_size=32, patch_size=8),
            projection_dim=16, image_text_hidden_size=16)
        torch.manual_seed(0)
        model, processor = BlipForImageTextRetrieval(config).eval(), Processor()
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i in range(3):
                paths.append(Path(folder) / f"{i}.png")
                Image.new("RGB", (32, 32), (i * 90, 0, 0)).save(paths[-1])
            text = processor(text=["x"] * 3)
            images = processor(images=[Image.open(p) for p in paths])
            with torch.inference_mode():
                logits = model(input_ids=text.input_ids, attention_mask=text.attention_mask,
                               pixel_values=images.pixel_values).itm_score
            expected = float(logits.softmax(dim=-1)[:, 1].max())
            cache = {}
            for store in (cache, cache, None):
                got = match_probability((model, processor), paths, "x", "cpu", store)
                self.assertAlmostEqual(got, expected, places=5)
            self.assertEqual(len(cache), 3)


if __name__ == "__main__":
    unittest.main()
