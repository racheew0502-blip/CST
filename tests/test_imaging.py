"""仅用合成病灶。CST_REFERENCE 可指向离线参考文件以进行附加校验。"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import imaging


class ImagingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.opts = {"space": "MNI152NLin2009cAsym"}
        self.left = [(-4, 0, -2), (-4, 2, -2), (-4, 0, 0), (-4, 0, 2)]
        self.right = [(4, 0, -2), (4, 0, 0), (4, 0, 2)]
        xyz = np.array(self.left + self.right)
        # 左侧各有效层的截面为 2、1、1，右侧为 1、1、1。坐标为世界毫米。
        a = np.eye(4)
        a[:3, 3] = -10
        np.savez(self.d/"toy.npz", n=7, shape=[21]*3, affine=a, ijk=xyz+10,
                 xyz=xyz, nlin6=xyz+[2, 0, 0], atlas=[1]*4+[2]*3)
        self.ref = imaging.Reference(self.d/"toy.npz")

    def mask(self, points, mm=1, reverse=False, shift=0, unit="mm", val=1, name="mask.nii"):
        shape = (20//mm + 1,)*3
        a = np.diag([float(mm)]*3+[1.])
        a[:3, 3] = [-10+shift, -10, -10]
        if reverse:
            a[0, 0] = -mm
            a[0, 3] = 10+shift
        data = np.zeros(shape, np.uint8)
        for pt in points:
            coord = np.linalg.solve(a, list(pt)+[1])[:3]
            self.assertTrue(np.allclose(coord, np.round(coord)))
            data[tuple(np.round(coord).astype(int))] = val
        img = nib.Nifti1Image(data, a)
        img.header.set_xyzt_units(unit)
        img.set_qform(a, 4)
        path = self.d/name
        nib.save(img, path)
        return path

    def measure(self, p, opts=None, **kwargs):
        row = {}
        imaging.measure(p, self.ref, self.opts if opts is None else opts, row, **kwargs)
        return row

    def test_bilateral_resolutions_orientation_and_origin(self):
        for mm in (1, 2):
            for flipped in (False, True):
                for side, pts, expected in [("left", self.left, .006), ("right", self.right, .003)]:
                    with self.subTest(mm=mm, flipped=flipped, side=side):
                        row = self.measure(self.mask(pts, mm, flipped, shift=2))
                        self.assertEqual(row["axis"], "LAS" if flipped else "RAS")
                        self.assertEqual(row["status"], "ok")
                        self.assertEqual(row["side"], side)
                        self.assertAlmostEqual(row["total_wll_ml"], expected)
                        self.assertAlmostEqual(row["source_ml"], len(pts)*mm**3/1000)

    def test_reversal_at_half_voxel_boundary(self):
        # 将 x 原点平移 1 mm，使目标模板 x=-4 落在 -5 与 -3 两层正中。
        # 最近邻半格规则在统一 RAS 后取 -3，不能随存储方向改变。
        for flipped in (False, True):
            p = self.mask([(-3, 0, 0)], mm=2, reverse=flipped, shift=1)
            row = self.measure(p)
            self.assertAlmostEqual(row["total_wll_ml"], .002)
            self.assertEqual(row["axis"], "LAS" if flipped else "RAS")

    def test_manual_conflict(self):
        for pts, wrong in [(self.left, "right"), (self.right, "left")]:
            row = self.measure(self.mask(pts), manual=wrong)
            self.assertEqual(row["status"], "review_side_conflict")
            self.assertNotIn("total_wll_ml", row)

    def test_space_lookup_and_coverage(self):
        p = self.mask([(-2, 0, 0)])
        self.assertEqual(self.measure(p)["total_wll_ml"], 0)
        self.assertAlmostEqual(self.measure(p, {"space":"MNI152NLin6Asym"})["total_wll_ml"], .002)
        with self.assertRaisesRegex(ValueError, "confirm_space"):
            self.measure(p, {"space":"unknown"})
        with self.assertRaisesRegex(ValueError, "incomplete_cst_coverage"):
            self.measure(self.mask(self.right, shift=8))

    def test_zero_empty_bilateral_and_manual_review(self):
        row = self.measure(self.mask([(-8, 0, 0)]))
        self.assertEqual((row["status"], row["total_wll_ml"]), ("ok", 0))
        with self.assertRaisesRegex(ValueError, "empty_mask"):
            self.measure(self.mask([]))
        p = self.mask(self.left+self.right)
        row = self.measure(p)
        self.assertEqual(row["status"], "review_side")
        self.assertNotIn("total_wll_ml", row)
        self.assertEqual((row["left_ml"], row["right_ml"]), (.006, .003))
        self.assertEqual(self.measure(p, manual="right")["total_wll_ml"], .003)
        self.assertEqual(self.measure(p, manual="exclude")["status"], "excluded_manual")

    def test_labels_and_header(self):
        with self.assertRaisesRegex(ValueError, "confirm_units"):
            self.measure(self.mask(self.left, unit="meter"))
        with self.assertRaisesRegex(ValueError, "not_1_or_2_mm"):
            self.measure(self.mask([], mm=3))
        p = self.mask(self.left, val=255)
        with self.assertRaisesRegex(ValueError, "check_nonbinary"):
            self.measure(p)
        self.assertEqual(self.measure(p, {**self.opts, "label":255})["total_wll_ml"], .006)
        img = nib.load(p)
        q = img.affine.copy()
        q[1, 3] += 1
        img.set_qform(q, 4)
        with self.assertRaisesRegex(ValueError, "qform_sform_disagree"):
            imaging.geometry(img, {}, {})

    def test_group_b_preference_and_duplicates(self):
        # 文件名故意与真实分辨率相反，确认读头而非依赖名称。
        a = self.mask(self.left, 1, name="toy_2mm.nii.gz")
        b = self.mask(self.left, 2, name="toy_1mm.nii.gz")
        self.mask(self.left, 1, name="unmapped.nii")
        opts = dict(pattern=r"(?P<id>toy)_[12]mm\.nii\.gz", source_mm=2)
        groups, excluded = imaging.discover(self.d, opts)
        self.assertEqual(list(groups), ["toy"])
        self.assertEqual(excluded[0]["path"], "unmapped.nii")
        self.assertEqual(imaging.select(self.d, groups["toy"], opts), b.name)
        with self.assertRaisesRegex(ValueError,"missing_target_2mm"):
            imaging.select(self.d, [a.name], opts)
        c=self.mask([],3,name="toy_3mm.nii.gz")
        with self.assertRaisesRegex(ValueError,"missing_target_2mm"):
            imaging.select(self.d, [a.name,c.name], opts)
        self.assertEqual(imaging.select(self.d,[a.name,b.name,c.name],opts),b.name)
        self.assertEqual(imaging.select(self.d,[b.name,c.name],dict(source_mm=3)),c.name)
        for files, cfg in [(groups["toy"], {}), ([b.name]*2, opts), (groups["toy"]+[b.name], opts)]:
            with self.assertRaisesRegex(ValueError, "ambiguous_duplicate"):
                imaging.select(self.d, files, cfg)

    @unittest.skipUnless(os.getenv("CST_REFERENCE"), "未指定离线参考文件")
    def test_hcpa_synthetic_masks(self):
        ref = imaging.Reference(Path(os.environ["CST_REFERENCE"]))
        shape, a = ref.data["shape"], ref.data["affine"]
        for bit, field in [(1, "left"), (2, "right")]:
            coords = ref.data["ijk"][:ref.n][ref.data["atlas"][:ref.n] & bit != 0]
            z, counts = np.unique(coords[:, 2], return_counts=True)
            # 全覆盖时每个有束层贡献相同，切片数乘最大面积即解析解。
            self.assertGreater(z.min(), 0)
            self.assertLess(z.max(), shape[2]-1)
            data = np.zeros(shape, np.uint8)
            data[tuple(coords.T)] = 1
            mask = nib.Nifti1Image(data, a)
            mask.header.set_xyzt_units("mm")
            p = self.d/"simulated.nii"
            nib.save(mask, p)
            row = {}
            imaging.measure(p, ref, self.opts, row, manual=field)
            self.assertAlmostEqual(row["total_wll_ml"], len(z)*counts.max()/1000)
            self.assertEqual(row[field+"_overlap_mm3"], len(coords))


if __name__ == "__main__":
    unittest.main()
