"""验证构建时的坐标重算与已安装文件的只读校验互相独立。"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare


class ReferenceChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "raw.npz"
        self.output = Path(tmp.name) / "checked.npz"
        self.coords = np.array([[1., 2., 3.]], dtype=np.float32)
        self.arrays = dict(ijk=np.zeros((1, 3), dtype=np.int16), xyz=self.coords,
                           peak=np.array([1], dtype=np.uint8))
        config = patch.dict(prepare.spec, {
            "without_nlin6_sha256": prepare.array_digest(self.arrays),
            "arrays_sha256": prepare.array_digest(dict(self.arrays, nlin6=self.coords)),
        })
        config.start()
        self.addCleanup(config.stop)

    def test_new_build_only(self):
        np.savez(self.raw, **self.arrays, nlin6=np.nextafter(self.coords, np.float32(0)))
        before = self.raw.read_bytes()
        with self.assertRaises(ValueError):
            prepare.verify(self.raw)
        with patch.object(prepare, "grid_coordinates", return_value=self.coords), patch("builtins.print"):
            prepare.finalize_build(self.raw, self.output)
        prepare.verify(self.output)
        self.assertEqual(before, self.raw.read_bytes())

    def test_changed_partition_or_wrong_coordinates_rejected(self):
        with patch.object(prepare, "grid_coordinates", return_value=self.coords + 1) as recompute, \
                patch("builtins.print"):
            np.savez(self.raw, **self.arrays, nlin6=self.coords + 1)
            with self.assertRaises(ValueError):
                prepare.finalize_build(self.raw, self.output)
            recompute.assert_called_once()
            self.arrays["peak"][0] = 2
            np.savez(self.raw, **self.arrays, nlin6=self.coords)
            with self.assertRaises(ValueError):
                prepare.finalize_build(self.raw, self.output)
            recompute.assert_called_once()
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(prepare.ref.is_file() and prepare.xfm.is_file(), "需要本地变换和参考表")
    def test_pinned_grid_matches_all_reference_coordinates(self):
        with np.load(prepare.ref, allow_pickle=False) as ref:
            actual = prepare.grid_coordinates(ref["ijk"], ref["xyz"])
            self.assertEqual(actual.shape, ref["nlin6"].shape)
            self.assertEqual(actual.tobytes(), ref["nlin6"].tobytes())
