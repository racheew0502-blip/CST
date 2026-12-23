"""在临时目录模拟完成的影像运行，不读取任何研究数据。"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import coverage_summary as summary


class CoverageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.inputs = Path(temp.name)
        self.out = self.inputs/"coverage"
        self.meta = {"mode": "extract", "status": "complete", "cohorts": {},
                     "thresholds_ml": [2.0, 5.25, 9.], "metric_mode": "six"}

    def add(self, cohort, records):
        file = self.inputs/cohort/"metrics.csv"
        file.parent.mkdir(exist_ok=True)
        with file.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["cohort", "subject_id", "status", *summary.labels, "qc", "resolution_mm"])
            for sid, state, load in records:
                other = [10, 0, 30, 80, 100] if self.meta["metric_mode"] == "six" else [""]*5
                writer.writerow([cohort, sid, state, load, *other, "", "2x2x2" if cohort == "group_b" else "1x1x1"])
        self.meta["cohorts"][cohort] = {"table_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}

    def calc(self):
        self.meta["group_b_mm"] = 2 if "group_b" in self.meta["cohorts"] else None
        (self.inputs/"run.json").write_text(json.dumps(self.meta), encoding="utf8")
        return summary.run(self.inputs, self.out)["cohorts"]

    def test_independent_counts_and_roundoff(self):
        self.add("group_a", [("01", "ok", 0), ("1", "ok", 2.0), ("2", "review_side", 8),
                        ("3", "ok", 5.249999999999999), ("4", "ok", 8.99999999)])
        self.add("group_b", [("01", "ok", 9)])
        result = self.calc()
        self.assertEqual(result["group_a"]["status"], {"ok":4, "review_side":1})
        self.assertEqual(result["group_a"]["metrics"]["total_wll_ml"]["zero"], 1)
        self.assertAlmostEqual(result["group_a"]["metrics"]["total_wll_ml"]["median"], 3.625)
        self.assertEqual(result["group_a"]["metrics"]["grid_ps"]["zero"], 4)
        self.assertEqual(result["group_b"]["metrics"]["weighted_max_ps"]["median"], 100)
        self.assertEqual([v["at_or_above"] for v in result["group_a"]["coverage"]], [3, 2, 0])
        self.assertEqual([v["proportion"] for v in result["group_b"]["coverage"]], [1, 1, 1])
        with (self.out/"coverage.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual(float(rows[0]["proportion"]), .75)
        self.assertEqual(json.loads((self.out/"summary.json").read_text(encoding="utf8"))["cohorts"], result)
        self.assertIn("Max-PS", (self.out/"summary.md").read_text(encoding="utf8"))
        with self.assertRaises(FileExistsError):
            self.calc()

    def test_only_total_with_custom_threshold(self):
        self.meta.update(metric_mode="total", thresholds_ml=[.3])
        self.add("group_b", [("a", "ok", .3), ("b", "ok", 0)])
        result = self.calc()
        self.assertEqual(list(result), ["group_b"])
        self.assertEqual(list(result["group_b"]["metrics"]), ["total_wll_ml"])
        self.assertEqual(result["group_b"]["coverage"][0]["proportion"], .5)
        self.assertNotIn("Max-PS", (self.out/"summary.md").read_text(encoding="utf8"))

    def test_header_only_and_no_valid_cases(self):
        self.add("group_a", [])
        self.add("group_b", [("a", "review_side", "")])
        for result in self.calc().values():
            self.assertEqual(result["n"], 0)
            self.assertIsNone(result["metrics"]["total_wll_ml"]["median"])
            self.assertIsNone(result["coverage"][0]["proportion"])
        with (self.out/"coverage.csv").open(encoding="utf-8-sig") as f:
            self.assertTrue(all(r["proportion"] == "" for r in csv.DictReader(f)))

    def test_reject_incomplete_run_and_changed_table(self):
        self.add("group_a", [("a", "ok", 4)])
        self.add("group_b", [("a", "ok", 7)])
        for k, val in [("status", "started"), ("mode", "trial"), ("thresholds_ml", []),
                       ("thresholds_ml", [3, 3]), ("thresholds_ml", [float("inf")])]:
            old = self.meta[k]
            self.meta[k] = val
            with self.assertRaises(ValueError):
                self.calc()
            self.meta[k] = old
        (self.inputs/"group_b/metrics.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.calc()
        self.assertFalse(self.out.exists())

    def test_reject_invalid_measurements_or_ids(self):
        for invalid in ["", -1, "NaN", "inf", "string"]:
            self.add("group_a", [("a", "ok", invalid)])
            with self.assertRaises(ValueError):
                self.calc()
        self.add("group_a", [("a", "ok", 1), ("a", "excluded_manual", "")])
        with self.assertRaisesRegex(ValueError, "重复"):
            self.calc()
        self.meta["metric_mode"] = "total"
        self.add("group_a", [("a", "ok", 1)])
        self.meta["metric_mode"] = "six"
        with self.assertRaisesRegex(ValueError, "max_wll"):
            self.calc()
        self.assertFalse(self.out.exists())


class ResolutionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.a, self.b, self.out = root/"a", root/"b", root/"out"
        self.batch(self.a, 2, [("01", "ok", 0, False), ("1", "ok", 6, True),
                              ("b", "ok", 6, True), ("c", "ok", 7, False)])
        self.batch(self.b, 3, [("1", "ok", 4, True), ("01", "ok", 5.249999999999999, False),
                              ("b", "ok", 0, False), ("c", "review_side", "", ""),
                              ("x", "ok", 5, False)])

    def batch(self, path, mm, rows, res=None, **extra):
        file = path/"group_b/metrics.csv"
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cohort","subject_id","status",*summary.labels,"flipped","resolution_mm"])
            for sid, state, value, flip in rows:
                w.writerow(["group_b", sid, state, value, *([""]*5), flip, res or "x".join([str(mm)]*3)])
        meta = dict(mode="extract", status="complete", reference="toy", metric_mode="total",
                    thresholds_ml=[5.25], group_b_mm=mm,
                    cohorts={"group_b":{"table_sha256":hashlib.sha256(file.read_bytes()).hexdigest()},
                             "group_a":{}})
        meta.update(extra)
        (path/"run.json").write_text(json.dumps(meta), encoding="utf8")

    def test_pair(self):
        r = summary.compare_batches(self.a, self.b, self.out)
        self.assertEqual((r["paired"],r["flip_mismatch"],r["only_2mm"],r["only_3mm"]), (2,1,1,1))
        self.assertAlmostEqual(r["mean_delta_ml"], 1.625)
        self.assertEqual((r["thresholds"][0]["upward"],r["thresholds"][0]["downward"]), (1,1))
        with self.assertRaises(FileExistsError):
            summary.compare_batches(self.a,self.b,self.out)

    def test_no_pair(self):
        self.batch(self.b, 3, [("01","ok",0,True)], "2.99x3x3.01")
        r = summary.compare_batches(self.a, self.b, self.out)
        self.assertIsNone(r["median_delta_ml"])
        with (self.out/"comparison.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(next(csv.DictReader(f))["upward"], "")
        self.assertIn("无法估计", (self.out/"comparison.md").read_text(encoding="utf8"))

    def test_pair_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            summary.compare_batches(self.b,self.a,self.out)
        row = ("01","ok",0,False)
        for extra in [{"res":"3x2x3"}, {"reference":"another"}, {"status":"failed"},
                      {"thresholds_ml":[3.1]}, {"metric_mode":"six"}]:
            self.batch(self.b, 3, [row], **extra)
            with self.assertRaises(ValueError):
                summary.compare_batches(self.a,self.b,self.out)
        self.batch(self.b, 3, [row, row])
        with self.assertRaisesRegex(ValueError, "重复"):
            summary.compare_batches(self.a,self.b,self.out)
        (self.b/"group_b/metrics.csv").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            summary.compare_batches(self.a,self.b,self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
