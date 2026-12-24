"""Regression test: the CT must be scaled to 0-1 (divided by 255) before it reaches the model.

On 2026-12-24 an edit left the "/ 255.0" conversion inside a comment, so the model received
raw uint8 values (0-255) and produced wrong maps. This test records the CT windows passed to
the model and checks their range. Synthetic data only; runs in a few seconds on CPU.

Run from the repository root:  python -m unittest tests.test_ct_normalisation -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_infer_9um import make_random_checkpoint, make_synthetic_case  # noqa: E402


class RecordingModel:
    """Wraps the stos model and records the CT windows it receives."""

    def __init__(self, model):
        self._m = model
        self.windows = []

    def __getattr__(self, name):
        return getattr(self._m, name)

    def __call__(self, ct, *args, **kwargs):
        self.windows.append(ct.detach().float().cpu().numpy().copy())
        return self._m(ct, *args, **kwargs)


class TestCtNormalisation(unittest.TestCase):
    def test_ct_is_scaled_to_unit_range_before_the_model(self):
        import torch
        import infer_9um

        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vol = make_synthetic_case(d)
            self.assertGreater(int(vol.max()), 1)  # the synthetic CT is uint8, not already 0-1
            w = make_random_checkpoint(d)
            device = torch.device("cpu")
            model, sm = infer_9um.load_model(w, device)
            pts, valid_hw, normals = infer_9um.load_tifxyz(d / "surface.tifxyz", 0, 0, 128, 128)
            rec = RecordingModel(model)
            prob, nwin = infer_9um.infer_surface(rec, sm, vol, pts, normals, valid_hw,
                                                 upsample_factor=2.0, batch_size=4, device=device, progress=False)
        self.assertGreater(nwin, 0)
        self.assertTrue(rec.windows, "the model was never called")
        ct = np.concatenate([x.ravel() for x in rec.windows])
        self.assertGreaterEqual(float(ct.min()), 0.0)
        self.assertLessEqual(float(ct.max()), 1.0 + 1e-6,
                             f"CT windows reach {float(ct.max()):.3f}; expected values in 0-1 (uint8 / 255)")
        self.assertGreater(float(ct.max()), 0.5, "CT windows are unexpectedly small")
        self.assertTrue(np.isfinite(prob[valid_hw]).any())


if __name__ == "__main__":
    unittest.main()
