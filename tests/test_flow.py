"""成对的合成 1/2/3 mm 病灶，隔离运行；不打开任何真实受试者文件。"""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"scripts"))
sys.path.insert(0,str(root/"vendor"))
import imaging
import pylesionload


def make_inputs(d):
    """模拟目录、翻转、空病灶和重名。"""
    cfg=json.loads((root/"config/imaging.example.json").read_text(encoding="utf8"))
    cfg["thresholds_ml"]=[1., 3., 6.]
    group_a=d/"group_a"; group_b=d/"group_b"
    for k,p in [("group_a",group_a),("group_b",group_b)]:
        p.mkdir()
        cfg[k].update(root=str(p),space="MNI152NLin2009cAsym",qc_first=1)
    def make(path,mm=2,right=False,empty=False):
        path.parent.mkdir(parents=True,exist_ok=True)
        a=np.diag([mm,mm,mm,1.])
        a[:3,3]=[-96,-132,-78]
        shape=tuple(np.array([192,228,192])//mm+1)
        data=np.zeros(shape,dtype=np.uint8)
        if not empty:
            data[70//mm:89//mm,107//mm:135//mm,72//mm:97//mm]=1
        img=nib.Nifti1Image(data[::-1] if right else data,a)
        img.header.set_xyzt_units("mm")
        img.set_qform(a,4)
        nib.save(img,path)
    for i in range(1,4):
        make(group_a/f"{i:04d}_mask.nii.gz",1,right=i==2,empty=i==3)
    (group_a/"subject_ids.txt").write_text("0001\n0002\n0003\n0004\n",encoding="utf8")
    make(group_b/"qc"/"ignored_lesion.nii.gz")
    make(group_b/"sample-01"/"mask_lesion_2mm.nii.gz")
    make(group_b/"sample-01"/"mask_lesion_1mm.nii.gz",1)
    make(group_b/"sample-01"/"T1.nii.gz")
    make(group_b/"sample-02"/"nested"/"lesion.nii.gz",2,right=True)
    make(group_b/"sample-03"/"unidentified.nii.gz")
    make(group_b/"sample-04"/"sample-99_lesion.nii.gz")
    make(group_b/"sample-05"/"lesion_a.nii.gz")
    make(group_b/"sample-05"/"lesion_b.nii.gz")
    (group_b/"sample-06").mkdir()
    # 加入只有 1 mm、只有 3 mm 和混有 1、3 mm 的目录，绝不以其补入 2 mm。
    make(group_b/"sample-07"/"lesion.nii.gz",1)
    make(group_b/"sample-08"/"lesion.nii.gz",3)
    make(d/"optional"/"sample-01"/"lesion_3mm.nii.gz",3)
    make(d/"optional"/"sample-01"/"lesion_1mm.nii.gz",1)
    make(d/"optional"/"sample-02"/"lesion_2mm.nii.gz",2)
    make(d/"optional"/"sample-08"/"lesion_3mm.nii.gz",3)
    cfg["group_b"]["flip_ids"]=["sample-02"]
    return cfg


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class FlowTest(unittest.TestCase):
    def test_strict_boundary(self):
        # 恰为 5% 的子区不判为受损。
        reg=np.ones((16,20),dtype=bool)
        lesion=np.zeros(20,dtype=bool)
        lesion[0]=True
        self.assertEqual(pylesionload.extract_lesion_load_cramer(reg,lesion)[0],0)
        lesion[1]=True
        self.assertEqual(pylesionload.extract_lesion_load_cramer(reg,lesion)[0],100)

    @unittest.skipUnless(os.environ.get("CST_REFERENCE"),"需要离线参考文件")
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            cfg=make_inputs(d)
            all_ids={p:sha(p) for p in d.rglob("*.nii.gz")}
            def launch(mode,name,fail=False):
                file=d/"mock.json"
                file.write_text(json.dumps(cfg),encoding="utf8")
                proc=subprocess.run([sys.executable,"-IB","-X","utf8",str(root/"scripts/imaging.py"),
                    mode,"--config",str(file),"--reference",os.environ["CST_REFERENCE"],
                    "--out",str(d/name)],text=True,encoding="utf8",capture_output=True,timeout=120)
                self.assertEqual(proc.returncode==0,not fail,proc.stdout+proc.stderr)
                return json.loads((d/name/"run.json").read_text(encoding="utf8"))
            def table(name,k):
                with (d/name/k/"metrics.csv").open(encoding="utf-8-sig") as f:
                    return {r["subject_id"]:r for r in csv.DictReader(f)}
            scan=launch("scan","scan")
            self.assertEqual(scan["cohorts"]["group_b"]["unique_ids"],8)
            self.assertEqual(scan["cohorts"]["group_a"]["missing_from_images"],1)
            self.assertNotIn("sample-01",(d/"scan/scan_summary.md").read_text(encoding="utf8"))
            self.assertNotIn("qc",(d/"scan/group_b/unmatched.csv").read_text(encoding="utf-8-sig"))
            trial=launch("trial","trial")
            self.assertEqual(trial["cohorts"]["group_b"]["unique_ids"],5)
            self.assertFalse((d/"trial/coverage").exists())
            run=launch("extract","run")
            self.assertEqual(run["status"],"complete")
            self.assertEqual(run["cohorts"]["group_b"]["n"],2)
            c=table("run","group_a"); g=table("run","group_b")
            self.assertEqual(c["0002"]["status"],"review_side")
            self.assertEqual(c["0003"]["status"],"empty_mask")
            self.assertEqual(g["sample-01"]["resolution_mm"],"2x2x2")
            self.assertEqual(g["sample-02"]["flipped"],"True")
            self.assertEqual(g["sample-03"]["status"],"no_lesion_candidate")
            self.assertEqual(g["sample-04"]["status"],"no_lesion_candidate")
            self.assertEqual(g["sample-05"]["status"],"ambiguous_duplicate")
            self.assertEqual(g["sample-06"]["status"],"no_lesion_candidate")
            for sid in ("sample-07","sample-08"):
                self.assertEqual(g[sid]["status"],"missing_target_2mm")
                self.assertEqual(g[sid]["total_wll_ml"],"")
            self.assertEqual(run["group_b_mm"],2)
            self.assertEqual(c["0001"]["resolution_mm"],"1x1x1")
            for field in ["total_wll_ml","max_wll","grid_ps","radial_ps","max_ps","weighted_max_ps"]:
                self.assertGreater(float(g["sample-01"][field]),0)
                self.assertEqual(g["sample-01"][field],g["sample-02"][field])
            self.assertEqual(len(list((d/"run/group_b/qc").glob("*.png"))),1)
            self.assertEqual(len((d/"run/coverage/coverage.csv").read_text().splitlines()),7)
            launch("extract","run",fail=True)
            # 模拟中断后的同一命令，完整缓存不应改写。
            run["status"]="stopped"
            (d/"run/run.json").write_text(json.dumps(run),encoding="utf8")
            pts=list((d/"run/group_b/cache").glob("*.json"))
            old=[p.stat().st_mtime_ns for p in pts]
            self.assertTrue(old)
            launch("extract","run")
            self.assertEqual(old,[p.stat().st_mtime_ns for p in pts])
            hashes=[sha(d/"run"/k/"metrics.csv") for k in ("group_a","group_b")]
            alt=json.loads((root/"config/group_b_3mm.example.json").read_text(encoding="utf8"))
            alt["thresholds_ml"]=cfg["thresholds_ml"]
            alt["group_b"].update(root=str(d/"optional"),space="MNI152NLin2009cAsym")
            private=d/"alt.json"
            private.write_text(json.dumps(alt),encoding="utf8")
            cmd=[sys.executable,"-IB","-X","utf8",str(root/"scripts/imaging.py"),"extract",
                 "--config",str(private),"--reference",os.environ["CST_REFERENCE"],"--out",str(d/"separate")]
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            proc=subprocess.run(cmd+["--batch-3mm"],text=True,encoding="utf8",capture_output=True,timeout=120)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            self.assertFalse((d/"separate/group_a").exists())
            self.assertEqual(hashes,[sha(d/"run"/k/"metrics.csv") for k in ("group_a","group_b")])
            other=table("separate","group_b")
            self.assertEqual(other["sample-01"]["resolution_mm"],"3x3x3")
            self.assertEqual(other["sample-02"]["status"],"missing_target_3mm")
            self.assertEqual(other["sample-08"]["status"],"ok")
            import coverage_summary
            pair=coverage_summary.compare_batches(d/"run",d/"separate",d/"pair")
            self.assertEqual(pair["paired"],1)
            alt["group_a"]=cfg["group_a"]
            private.write_text(json.dumps(alt),encoding="utf8")
            self.assertNotEqual(subprocess.run(cmd[:-1]+[str(d/"reject"),"--batch-3mm"],capture_output=True).returncode,0)
            self.assertFalse((d/"reject").exists())
            cfg["metric_mode"]="total"
            cfg["group_b"]["enabled"]=False
            cfg["group_a"]["flip_ids"]=["0001","0002"]
            launch("extract","one")
            t=table("one","group_a")
            self.assertEqual(t["0001"]["status"],"review_flip_conflict")
            self.assertEqual(t["0002"]["total_wll_ml"],c["0001"]["total_wll_ml"])
            self.assertEqual(t["0002"]["max_ps"],"")
            self.assertTrue(all(sha(p)==old for p,old in all_ids.items()))


if __name__=="__main__":
    unittest.main()
