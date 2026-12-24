"""Tests for infer_9um.py on synthetic data (no scroll data, no downloaded weights).

Run from the repository root:  python -m unittest discover -s tests -v
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "infer_9um.py"


def make_synthetic_case(d: Path):
    """A flat synthetic surface at z=100 inside a 200^3 uint8 volume, with a tifxyz at scale 1/4."""
    import tifffile
    import zarr

    rng = np.random.default_rng(0)
    vol = rng.integers(20, 235, size=(200, 200, 200), dtype=np.uint8)
    np.save(d / "vol.npy", vol)
    zarr.open_array(str(d / "vol.zarr"), mode="w", shape=vol.shape, chunks=(64, 64, 64), dtype="uint8")[:] = vol
    td = d / "surface.tifxyz"
    td.mkdir()
    g = 32  # 32x32 grid nodes at scale 0.25 -> 128x128 segment pixels
    yy, xx = np.meshgrid(np.arange(g) * 4.0 + 30.0, np.arange(g) * 4.0 + 30.0, indexing="ij")
    tifffile.imwrite(td / "x.tif", xx.astype(np.float32))
    tifffile.imwrite(td / "y.tif", yy.astype(np.float32))
    tifffile.imwrite(td / "z.tif", np.full((g, g), 100.0, np.float32))
    (td / "meta.json").write_text(json.dumps({"format": "tifxyz", "scale": [0.25, 0.25]}))
    return vol


def make_random_checkpoint(d: Path) -> Path:
    """Random-initialised stos with the released architecture, saved in the stos checkpoint format."""
    import torch
    import stos_model as sm

    torch.manual_seed(0)
    settings = {"net": "residual", "widths": (16, 32, 64, 128, 160, 160), "blocks": None, "stem": "strided",
                "norm": "spacing", "field_width": 48, "field_stride": 4, "attention": 0,
                "standardization": "none", "ink_head": "linear", "view_side": 128}
    model = sm.stos(sm.config_from_settings(settings))
    p = d / "random_stos.pt"
    torch.save({"settings": settings, "teacher": model.state_dict(), "update": 0}, p)
    return p


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, timeout=900)


class TestWeightsResolution(unittest.TestCase):
    def test_invalid_url_exits_with_clear_message(self):
        r = run_cli("--volume", "x.zarr", "--tifxyz", "x", "--out", "x", "--weights-url", "not_a_url")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--weights", r.stderr)

    def test_missing_weights_file(self):
        r = run_cli("--volume", "x.zarr", "--tifxyz", "x", "--out", "x", "--weights", "does_not_exist.pt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not found", r.stderr)

    def test_sha256_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake.pt"
            p.write_bytes(b"not a checkpoint")
            r = run_cli("--volume", "x.zarr", "--tifxyz", "x", "--out", "x", "--weights", p)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("sha256 mismatch", r.stderr)


class TestSyntheticInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls._tmp.name)
        make_synthetic_case(cls.d)
        cls.w = make_random_checkpoint(cls.d)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def infer(self, volume, name, *extra):
        out = self.d / name
        r = run_cli("--volume", volume, "--tifxyz", self.d / "surface.tifxyz", "--out", out,
                    "--weights", self.w, "--no-sha-check", "--device", "cpu", "--threads", "2", "--size", "128", *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        for ext in (".npy", ".tif", ".png"):
            self.assertTrue(Path(str(out) + ext).exists(), ext)
        info = json.loads(r.stdout)
        return np.load(str(out) + ".npy"), info

    def test_npy_and_zarr_give_same_map(self):
        a, info = self.infer(self.d / "vol.npy", "from_npy")
        b, _ = self.infer(self.d / "vol.zarr", "from_zarr")
        self.assertEqual(a.shape, (128, 128))
        self.assertEqual(a.dtype, np.float32)
        fin = np.isfinite(a)
        self.assertGreater(fin.mean(), 0.90)
        self.assertTrue(((a[fin] >= 0) & (a[fin] <= 1)).all())
        np.testing.assert_array_equal(a, b)
        self.assertGreater(info["windows"], 0)

    def test_tta_runs(self):
        a, info = self.infer(self.d / "vol.npy", "tta", "--tta")
        self.assertTrue(info["tta"])
        self.assertTrue(np.isfinite(a).any())

    def test_cropped_volume_needs_origin(self):
        full, _ = self.infer(self.d / "vol.npy", "full")
        sub = np.load(self.d / "vol.npy")[20:180]
        np.save(self.d / "sub.npy", sub)
        cut, _ = self.infer(self.d / "sub.npy", "from_sub", "--volume-origin", "20", "0", "0")
        np.testing.assert_array_equal(full, cut)
        r = run_cli("--volume", self.d / "sub.npy", "--tifxyz", self.d / "surface.tifxyz", "--out", self.d / "bad",
                    "--weights", self.w, "--no-sha-check", "--device", "cpu", "--size", "128")
        # without the origin the coordinates are shifted by 20 voxels: the run may finish, but the map is wrong
        if r.returncode == 0:
            wrong = np.load(str(self.d / "bad") + ".npy")
            self.assertFalse(np.array_equal(full, wrong, equal_nan=True))
        # a cropped file that does not contain the surface must fail with a clear message, not a traceback
        np.save(self.d / "top.npy", np.load(self.d / "vol.npy")[:60])
        r = run_cli("--volume", self.d / "top.npy", "--tifxyz", self.d / "surface.tifxyz", "--out", self.d / "bad2",
                    "--weights", self.w, "--no-sha-check", "--device", "cpu", "--size", "128")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("outside the volume", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
