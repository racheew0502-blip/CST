"""影像清点、采样和测量。"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import zlib

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base/"vendor"))
sys.path.insert(0, str(base/"scripts"))
import pylesionload as ops
import coverage_summary
from configure import cohort_keys

spaces = {"MNI152NLin6Asym": "nlin6", "MNI152NLin2009cAsym": "xyz"}
fields = ("cohort subject_id status total_wll_ml max_wll grid_ps radial_ps max_ps weighted_max_ps small_peak_only flipped centroid_x_mm side left_ml right_ml "
          "source_ml left_fraction right_fraction midline_fraction left_overlap_mm3 "
          "right_overlap_mm3 source_space resolution_mm grid axis unit affine "
          "space_hint notes path sha256 qc").split()
stopping = False


def request_stop(*_):
    global stopping
    stopping = True


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_text(path: Path, text: str) -> None:
    temp = path.with_name(path.name+".part")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def dump(path: Path, data) -> None:
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def save_csv(path: Path, columns, rows) -> None:
    temp = path.with_name(path.name+".part")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def grid_hint(img) -> str:
    # 仅作为核对线索。同一形状与仿射不证明配准所用模板。
    if img.shape[:3] in [(91,109,91), (182,218,182)]:
        return "check_NLin6"
    if img.shape[:3] in [(193,229,193), (97,115,97)]:
        return "check_2009c"
    return "unknown"


def geometry(img, row: dict, opts: dict) -> None:
    if not isinstance(img,(nib.Nifti1Image, nib.Nifti2Image)) or len(img.shape)!=3:
        raise ValueError("not_3d_nifti")
    a = img.affine
    if not np.isfinite(a).all() or abs(np.linalg.det(a[:3,:3])) < 1e-8:
        raise ValueError("invalid_affine")
    res = nib.affines.voxel_sizes(a)
    unit = img.header.get_xyzt_units()[0]
    row.update(grid="x".join(map(str,img.shape)),resolution_mm="x".join(f"{v:g}" for v in res),
               axis="".join(nib.aff2axcodes(a)),unit=unit,affine=json.dumps(a.tolist()),
               space_hint=grid_hint(img))
    q,qc = img.get_qform(coded=True)
    s,sc = img.get_sform(coded=True)
    if not qc and not sc:
        raise ValueError("missing_spatial_code")
    if qc and sc and not np.allclose(q,s,atol=.01,rtol=0):
        raise ValueError("qform_sform_disagree")
    if unit!="mm" and not (unit=="unknown" and opts.get("unknown_units_confirmed_mm") is True):
        raise ValueError("confirm_units")
    target=opts.get("source_mm")
    if target is not None:
        if not np.allclose(res,target,atol=.01,rtol=0):
            raise ValueError(f"missing_target_{target}mm")
    elif not any(np.allclose(res,v,atol=.01,rtol=0) for v in (1,2)):
        raise ValueError("not_1_or_2_mm")
    if not np.allclose(res,img.header.get_zooms()[:3],atol=.01,rtol=0):
        raise ValueError("header_voxel_size_conflict")
    if np.prod(img.shape,dtype=float)>40000000:
        raise ValueError("unexpected_grid_size")


def nearest(positions, affine, shape):
    pts = nib.affines.apply_affine(np.linalg.inv(affine),positions)
    ind = np.floor(pts+.5).astype(np.int32)
    inside = ((ind>=0) & (ind<np.asarray(shape))).all(axis=1)
    ind[~inside] = 0
    return tuple(ind.T),inside


class Reference:
    """在模板全部非零体素上计算积分，与先重采样全脑再相交等价。"""
    def __init__(self, path: Path):
        with np.load(path,allow_pickle=False) as f:
            self.data = {k:f[k] for k in f.files}
        self.n = int(self.data["n"])
        self.shape = self.data["shape"]
        self.vox = abs(np.linalg.det(self.data["affine"][:3,:3]))
        self.z = self.data["ijk"][:self.n,2]
        self.sides = []
        for bit in [1,2]:
            inside = (self.data["atlas"][:self.n] & bit)>0
            counts = np.bincount(self.z[inside],minlength=self.shape[2])
            if counts.max()==0:
                raise ValueError("empty_tract")
            self.sides.append((inside, counts))
        self.cache_key = None
        self._setup_six()

    def _setup_six(self):
        # 将同层体素排成列并零填充，完整保留每层面积和交叠。
        # 这种表示按原轴位全层积分，不会跳过中间空层。
        self.left, counts = self.sides[0]
        nz = int(self.shape[2])
        self.col = self.z[self.left]
        self.rank = np.empty(len(self.col), dtype=int)
        for z in np.unique(self.col):
            self.rank[self.col==z] = np.arange(counts[z])
        self.tract = np.zeros((int(counts.max()),nz),dtype=bool)
        self.tract[self.rank,self.col] = True
        self.partitions={}
        for name in ("grid","radial"):
            if name in self.data:
                self.partitions[name]=((self.data[name][None,:] & (1 << np.arange(16)[:,None]))!=0)
                if not self.partitions[name].any(axis=1).all():
                    raise ValueError("empty_region")
        if "peak" in self.data:
            lab=self.data["peak"].astype(int)
            if not (np.array_equal(lab>0,self.left) and set(lab[self.left])==set(range(1,17))):
                raise ValueError("invalid_peak_template")
            self.cells=(lab[self.left]-1)*nz+self.col
            self.area=np.bincount(self.cells,minlength=16*nz).reshape(16,nz)
            self.weights=self.area.sum(axis=1)/self.area.sum()

    def score(self, left_bits, bits, six):
        """按同一张掩膜计算，百分数范围 0 到 100。"""
        dense=np.zeros_like(self.tract)
        dense[self.rank,self.col]=left_bits
        integral,profile=ops.calculate_prob_weighted_lesion_load(self.tract,dense)
        values=dict(total_wll_ml=float(integral*self.vox/1000))
        if not six:
            return values
        values["max_wll"]=float(np.max(profile))
        for name in ("grid","radial"):
            pct,_=ops.extract_lesion_load_cramer(self.partitions[name],bits)
            values[name+"_ps"]=float(pct)
        # 16 个互斥分区，分母为每个子区所在层的模板体素数。
        hit=np.bincount(self.cells[left_bits],minlength=self.area.size).reshape(self.area.shape)
        frac=np.divide(hit,self.area,out=np.full(self.area.shape,np.nan),where=self.area>0)
        peak=np.nanmax(frac,axis=1)
        flags=(frac==peak[:,None]) & (peak[:,None]>0)
        values.update(max_ps=float(peak.mean()*100),
                      weighted_max_ps=float(np.average(peak,weights=self.weights)*100),
                      small_peak_only=int(np.sum(flags.any(axis=1) & ~((self.area>1)&flags).any(axis=1))))
        return values

    def extract(self, mask, affine, space):
        pts = self.data[spaces[space]]
        key = (space,mask.shape,affine.tobytes())
        if key!=self.cache_key:
            xyz=pts[:self.n]
            coords,valid = nearest(xyz,affine,mask.shape)
            if not np.all(valid):
                raise ValueError("incomplete_cst_coverage")
            self.coords = coords
            self.cache_key = key
        bits = mask[self.coords]
        results = []
        for inside,counts in self.sides:
            overlap = np.bincount(self.z[inside & bits],minlength=self.shape[2])
            weights = counts.max()/np.maximum(counts,1)
            profile = overlap * weights
            area = (profile[1:]+profile[:-1]).sum()/2
            results.append((float(area*self.vox/1000),float(overlap.sum()*self.vox)))
        return results,bits

    def montage(self, mask, affine, space, file):
        points=self.data[spaces[space]][self.n:]
        coords,valid = nearest(points,affine,mask.shape)
        gray = self.data["grey"]
        lesion = (mask[coords] & valid).reshape(gray.shape)
        tract = self.data["atlas"][self.n:].reshape(gray.shape)
        color = np.repeat(gray[...,None],3,axis=-1)
        color[tract>0] = [25,205,220]
        color[lesion] = [225,75,59]
        color[lesion & (tract>0)] = [255,230,20]
        w,h,_ = gray.shape
        screen = Image.new("RGB",(4*w,2*h+25))
        draw = ImageDraw.Draw(screen)
        for j,z in enumerate(self.data["z"]):
            x,y=j%4*w,j//4*h
            screen.paste(Image.fromarray(color[:,::-1,j].transpose(1,0,2)),(x,y))
            draw.text((x+4,y+3),f"L  z={int(z)+int(self.data['affine'][2,3])}",fill='white')
            draw.text((x+w-18,y+3),"R",fill="white")
        draw.text((5,h*2+4),"RAS | Cyan: HCPA   Red: lesion   Yellow: overlap   Selected slices only",fill="white")
        screen.save(file)


def discover(root: Path, opts: dict):
    """按配置从文件名或目录提取 ID，空目录也进入清单。"""
    pattern = re.compile(opts["pattern"],re.I)
    if "id" not in pattern.groupindex:
        raise ValueError("pattern 缺少 id 组")
    by_id,exclusions = {},[]
    nested = opts.get("layout")=="subject_dirs"
    id_pattern = re.compile(opts["subject_dir_pattern"], re.I) if nested else None
    skip = {k.casefold() for k in opts.get("skip_dirs",[])}
    def fail(error):
        raise error
    for base,dirs,files in os.walk(root,onerror=fail,followlinks=False):
        if stopping:
            raise InterruptedError("任务已请求停止")
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.casefold() not in skip)
        if opts.get("layout")=="flat":
            # 组 A 仅接受指定目录根下的掩膜，跳过其他子项目。
            dirs[:]=[]
        if nested and Path(base)==root:
            selected=[]
            for d in dirs:
                if not id_pattern.fullmatch(d):
                    exclusions.append(dict(path=d+"/",reason="unexpected_directory"))
                    continue
                by_id[d]=[]
                if (root/d).is_symlink():
                    exclusions.append(dict(path=d+"/",reason="skip_directory_link"))
                    continue
                selected.append(d)
            dirs[:]=selected
        for name in sorted(files):
            if not name.lower().endswith((".nii",".nii.gz")) or name.startswith("."):
                continue
            p=Path(base)/name
            relative=p.relative_to(root).as_posix()
            match=pattern.fullmatch(relative)
            sid=match.group("id") if match else ""
            why=None
            if p.is_symlink():
                why="skip_file_link"
            elif not sid or not re.fullmatch(r"[a-zA-Z0-9][\w.-]*",sid):
                why="unmatched_pattern"
            elif nested:
                # 仅选已知的病灶命名，无法区分的数据仍进入只读头信息清单。
                expected=opts.get("exact_relative_name","").replace("{id}",sid)
                other_ids=(m.group(0) for m in id_pattern.finditer(relative))
                if sid not in by_id or any(k.upper()!=sid.upper() for k in other_ids):
                    why="conflicting_id"
                elif expected:
                    if relative.split("/",1)[1]!=expected:
                        why="not_selected_filename"
                elif re.search(opts["exclude_name"],name,re.I):
                    why="not_lesion_image"
                elif not re.search(opts["lesion_name"],name,re.I):
                    why="unconfirmed_lesion_name"
            if why:
                exclusions.append(dict(path=relative,reason=why))
            else:
                by_id.setdefault(sid,[]).append(relative)
    return by_id,exclusions


def select(root: Path, candidates: list[str], opts: dict, audit=None):
    """组 B 每批固定一个源分辨率。只按原始头信息选择，绝不跨分辨率补人。"""
    if not candidates:
        raise ValueError("no_lesion_candidate")
    target=opts.get("source_mm")
    if target is None:
        if len(candidates)==1:
            return candidates[0]
        raise ValueError("ambiguous_duplicate")
    matches=[]
    for rel in candidates:
        img=nib.load(root/rel)
        res=nib.affines.voxel_sizes(img.affine)
        if audit is not None:
            audit.append(dict(path=rel, resolution_mm="x".join(f"{x:g}" for x in res),
                              target_mm=target, target_match=bool(np.allclose(res,target,atol=.01,rtol=0))))
        if np.allclose(res,target,atol=.01,rtol=0):
            matches.append(rel)
    if not matches:
        raise ValueError(f"missing_target_{target}mm")
    if len(matches)!=1:
        raise ValueError("ambiguous_duplicate")
    return matches[0]


def measure(path, ref, opts, row, qc_file=None, manual=None):
    img = nib.load(path)
    geometry(img,row,opts)
    space = opts.get("space","unknown")
    if space not in spaces:
        raise ValueError("confirm_space")
    # 无插值翻转和重排轴，固定半体素恰好等距时的选点方向。
    img = nib.as_closest_canonical(img)
    data = np.asanyarray(img.dataobj)
    if data.dtype.kind not in "ufib" or not np.isfinite(data).all():
        raise ValueError("invalid_voxels")
    if opts.get("label") is None:
        if data.min()<0 or not np.all((data==0)|(data==1)):
            raise ValueError("check_nonbinary")
        mask = data==1
    else:
        label=opts["label"]
        if type(label)!=int or label<=0 or not np.all(np.isin(data,[0,label])):
            raise ValueError("check_label")
        mask = data==label
    count = int(np.count_nonzero(mask))
    if not count:
        raise ValueError("empty_mask")
    if count>mask.size*.5:
        raise ValueError("check_large_mask")
    xs = nib.affines.apply_affine(img.affine,np.argwhere(mask))[:,0]
    left,right = float((xs<-.01).mean()),float((xs>.01).mean())
    row.update(source_ml=float(count*abs(np.linalg.det(img.affine[:3,:3]))/1000),
               left_fraction=left,right_fraction=right,midline_fraction=max(0.,1-left-right))
    # 两个队列均为已经统一到左侧的掩膜，默认禁止再次翻转。
    # 仅对明确列出的、源图质心仍在右侧的个案作物理镜像。
    sid=row.get("subject_id","")
    centroid=float(xs.mean())
    aligned=opts.get("aligned_left",False)
    mirror=sid in opts.get("flip_ids",[])
    row.update(centroid_x_mm=centroid,flipped=False)
    if sid in opts.get("exclude_ids",[]):
        row.update(status="excluded_manual",notes="config_exclusion")
        return
    if mirror and (centroid<=0 or right<=left):
        row.update(status="review_flip_conflict",notes="listed_for_flip_but_not_right")
        return
    row["flipped"]=mirror
    affine=img.affine
    if mirror:
        # 在源空间物理坐标 x=0 处镜像。先重排回 RAS 再取最近邻，确保半格平局方向相同。
        reflected=np.diag([-1.,1.,1.,1.]) @ affine
        order=nib.orientations.io_orientation(reflected)
        affine=reflected @ nib.orientations.inv_ornt_aff(order,mask.shape)
        mask=nib.orientations.apply_orientation(mask,order)
    ((l,lo),(r,ro)),bits=ref.extract(mask,affine,space)
    row.update(left_ml=l,right_ml=r,left_overlap_mm3=lo,right_overlap_mm3=ro)
    if aligned:
        row.update(side="left",notes="manual_flip" if mirror else "aligned_left")
        x_after=-centroid if mirror else centroid
        same,opposite=(right,left) if mirror else (left,right)
        if x_after>=0 or same<=opposite:
            row.update(status="review_side",notes="check_unexpected_right_or_midline")
        else:
            row["status"]="ok"
            if same<opts.get("warning_side_fraction",.95) or ro>0:
                row["notes"]+="|review_crossing"
    else:
        # 只供测试合成左右图；正式配置在 validate 中要求 aligned_left。
        side=manual or ("left" if left>=.95 else ("right" if right>=.95 else "review"))
        row["side"]=side
        row["status"]="ok"
        if side=="exclude":
            row["status"]="excluded_manual"
        elif side=="review":
            row["status"]="review_side"
        elif (side=="left" and right>=.95) or (side=="right" and left>=.95):
            row["status"]="review_side_conflict"
    if row["status"]=="ok":
        if row["side"]=="left":
            values=ref.score(bits[ref.left],bits,opts.get("metric_mode")=="six")
            if abs(values["total_wll_ml"]-l)>1e-9:
                raise ValueError("wll_recheck_failed")
            row.update(values)
        else:
            row["total_wll_ml"]=r
    if aligned and row["status"]=="ok" and "review_crossing" in row["notes"]:
        # 保留量值用于核查。仅确认是真实偏左跨线病灶后，才允许进入阈值分母。
        if sid in opts.get("accept_crossing_ids",[]):
            row["notes"]+="|confirmed"
        else:
            row["status"]="review_crossing"
    if qc_file is not None:
        ref.montage(mask,affine,space,qc_file)
        row["qc"]="qc/"+qc_file.name


def summarize(rows, mode, unmatched, thresholds):
    values = [r["total_wll_ml"] for r in rows if r["status"]=="ok"]
    result = dict(mode=mode,unique_ids=len(rows),unmatched_files=unmatched,
                  status=dict(Counter(r["status"] for r in rows)),
                  n=len(values),geometry=dict(Counter((r.get("grid","?")+" "+r.get("resolution_mm","?")+" "+r.get("axis","?")) for r in rows)))
    result.update(flipped=sum(bool(r.get("flipped")) for r in rows),
                  review_crossing=sum("review_crossing" in r.get("notes","") for r in rows))
    if values:
        result.update(quantiles_ml=np.percentile(values,[0,25,50,75,100]).tolist(),
                      at_or_above_ml={str(c):sum(v>=c or (v>0 and abs(v-c)<=1e-12) for v in values) for c in thresholds})
    return result


def process(cohort, opts, ref, dest, mode, token):
    root = Path(opts["root"]).expanduser().resolve(strict=True)
    if not root.is_dir() or root==Path("/") or dest.resolve().is_relative_to(root):
        raise ValueError("请将输出目录与指定输入目录分开")
    dest.mkdir(parents=True,exist_ok=True)
    qc = dest/"qc"
    qc.mkdir(exist_ok=True)
    cache = dest/"cache"
    cache.mkdir(exist_ok=True)
    groups, exclusions = discover(root,opts)
    if mode=="scan":
        # 仅盘点时也记录未匹配文件的几何，便于识别未知 组 B 文件名。
        def extra_headers():
            for idx,entry in enumerate(exclusions):
                if entry["reason"] in ("skip_file_link","skip_directory_link","unexpected_directory"):
                    continue
                if stopping:
                    raise InterruptedError()
                row=dict(path=entry["path"],status="unmatched_pattern")
                try:
                    geometry(nib.load(root/entry["path"]),row,opts)
                except (OSError, ValueError, EOFError, nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError, zlib.error) as exc:
                    row["notes"]=str(exc)[:300]
                if idx % 100 == 0:
                    print("待核文件名",idx+1,"/",len(exclusions),flush=True)
                yield row
        save_csv(dest/"unmatched_headers.csv",fields,extra_headers())
    missing_ids = (set(opts["flip_ids"])|set(opts["exclude_ids"])|set(opts["accept_crossing_ids"]))-set(groups)
    if missing_ids:
        raise ValueError("人工名单中有未识别 ID，请核对队列和文件名")
    dump(dest/"settings.json",{"cohort":cohort,"config":opts,"mode":mode,"fingerprint":token})
    save_csv(dest/"candidates.csv",["subject_id","path"],
             (dict(subject_id=j,path=r) for j in sorted(groups) for r in groups[j]))
    todo=sorted(groups)
    if mode=="trial":
        todo=sorted(todo, key=lambda sid: (not groups[sid],sid))[:opts["trial_people"]]
    rows=[]
    audit=[]
    print(f"{cohort}: {len(groups)} 个候选 ID，{len(exclusions)} 个未匹配文件，本轮 {len(todo)} 人",flush=True)
    for i,sid in enumerate(todo,1):
        if stopping:
            raise InterruptedError("已保存逐例检查点")
        item = dict(cohort=cohort,subject_id=sid,source_space=opts["space"],status="pending")
        try:
            rel=select(root,groups[sid],opts,audit)
            item.update(path=rel)
            path=root/rel
            if mode=="scan":
                geometry(nib.load(path),item,opts)
                item["status"]="header_ok"
            else:
                filehash=digest(path)
                item["sha256"]=filehash
                key=hashlib.sha256(json.dumps([token,sid,rel,filehash,i<=opts["qc_first"]]).encode()).hexdigest()
                point=cache/(key+".json")
                imgfile=qc/(key[:20]+".png") if i<=opts["qc_first"] else None
                if point.exists() and (not imgfile or imgfile.exists()):
                    item=json.loads(point.read_text(encoding="utf8"))
                else:
                    measure(path,ref,opts,item,imgfile)
                    dump(point,item)
        except (ValueError,OSError,EOFError,OverflowError,IndexError,nib.filebasedimages.ImageFileError,
                nib.spatialimages.HeaderDataError,np.linalg.LinAlgError,zlib.error) as error:
            item.pop("total_wll_ml",None)
            item["status"]=str(error) if re.fullmatch("[a-z_0-9]+",str(error)) else "read_error"
            item["notes"]=str(error)[:300]
        rows.append(item)
        if i%25==0 or i==len(todo) or i==1:
            print(f"{cohort} {mode} {i}/{len(todo)} 最近状态 {item['status']}",flush=True)
            dump(dest/"progress.json",dict(processed=i,total=len(todo),updated=datetime.now(timezone.utc).isoformat()))
    if opts.get("source_mm") is not None:
        save_csv(dest/"candidate_headers.csv",["path","resolution_mm","target_mm","target_match"],audit)
    save_csv(dest/"review.csv",fields,(r for r in rows if r["status"] not in ("ok","header_ok") or
            "review_crossing" in r.get("notes","") or r.get("flipped") or r.get("small_peak_only")))
    save_csv(dest/"unmatched.csv",["path","reason"],exclusions)
    name="inventory.csv" if mode=="scan" else "metrics.csv"
    save_csv(dest/name,fields,rows)
    summary=summarize(rows,mode,len(exclusions),opts["thresholds_ml"])
    if opts.get("source_mm") is not None:
        summary["source_mm"]=opts["source_mm"]
    summary["unmatched_reasons"]=dict(Counter(x["reason"] for x in exclusions))
    summary["selected_source_count"]=sum(bool(r.get("path")) for r in rows)
    summary["resolution_counts"]=dict(Counter(r.get("resolution_mm","unchecked") for r in rows))
    summary["subject_list_present"] = (root/"subject_ids.txt").is_file()
    if summary["subject_list_present"]:
        try:
            roster=[a.strip() for a in (root/"subject_ids.txt").read_text(encoding="utf-8-sig").splitlines() if a.strip()]
            summary.update(roster_entries=len(roster),roster_duplicates=len(roster)-len(set(roster)),
                           missing_from_images=len(set(roster)-set(groups)),not_in_roster=len(set(groups)-set(roster)))
            save_csv(dest/"roster_diff.csv",["subject_id","reason"],
                     (dict(subject_id=k,reason="no_image" if k not in groups else "not_in_list")
                      for k in sorted(set(roster)^set(groups))))
        except UnicodeError:
            summary["roster_unreadable"]=True
    summary["table_sha256"]=digest(dest/name)
    dump(dest/"summary.json",summary)
    print(cohort,summary["status"],"负荷有效人数" if mode!="scan" else "已核查人数",summary["n"] if mode!="scan" else summary["unique_ids"],flush=True)
    return summary


def validate(cfg, alternative=False):
    """拒绝无效选项，避免不同图谱或不同分析范围静默混用。"""
    first, second = cohort_keys(cfg)
    if cfg[second + "_mm"] != (3 if alternative else 2):
        raise ValueError("组 B 批次和配置不符。主任务只用 2 mm，可选任务只用 3 mm。")
    if alternative and (cfg[first].get("enabled") is not False or cfg[second].get("enabled") is not True):
        raise ValueError("3 mm 任务仅允许启用 组 B")
    if cfg["metric_mode"] not in ("six","total") or type(cfg["trial_people"])!=int or cfg["trial_people"]<1:
        raise ValueError("检查 metric_mode 和 trial_people")
    cuts=cfg["thresholds_ml"]
    if not cuts or not all(type(x) in (float,int) and np.isfinite(x) and x>0 for x in cuts) or len(cuts)!=len(set(cuts)):
        raise ValueError("检查 thresholds_ml")
    atlas=cfg["template"]
    if (atlas["id"]!="hcpa" or atlas["hemisphere"]!="left" or atlas["target_mm"]!=1
        or atlas["reference_space"]!="MNI152NLin2009cAsym" or atlas["regions"]!=16):
        raise ValueError("当前版本固定 HCPA 左侧 1 mm 模板")
    for name in (first, second):
        v=cfg[name]
        if not v["enabled"]:
            continue
        if v["aligned_left"] is not True or not .5<v["warning_side_fraction"]<=1:
            raise ValueError("本版要求以左侧为分析参照")
        for key in ("flip_ids","exclude_ids","accept_crossing_ids"):
            ids=v[key]
            if not isinstance(ids,list) or not all(isinstance(s,str) and s for s in ids) or len(ids)!=len(set(ids)):
                raise ValueError("检查分队列的翻转或排除名单")
        if (set(v["flip_ids"])|set(v["accept_crossing_ids"])) & set(v["exclude_ids"]):
            raise ValueError("翻转与排除名单重叠")
        if not Path(v["root"]).expanduser().is_absolute():
            raise ValueError("请使用绝对路径")
    if cfg[first]["enabled"] and cfg[second]["enabled"]:
        a,b=(Path(cfg[k]["root"]).expanduser().resolve() for k in (first, second))
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("两队列不可使用相同或嵌套的输入目录")


def scan_report(meta, root):
    """仅给出汇总计数；不输出任何路径、受试者标识或样本行。"""
    lines=["# 影像盘点", "", "仅查文件名与头信息。能读文件头不代表病灶、空间和翻转已经核实。"]
    for name, info in meta["cohorts"].items():
        title=name.upper()+(f" ｜ {info['source_mm']} mm" if info.get("source_mm") else "")
        lines.extend(["", "## "+title, "",
                      f"识别 ID {info['unique_ids']} 个，选到候选影像 {info['selected_source_count']} 份。",
                      f"另有 {info['unmatched_files']} 个待核文件或目录。", ""])
        for key, heading in [("status","人数"), ("geometry","网格和方向"), ("unmatched_reasons","未匹配原因")]:
            lines.extend(["| "+heading+" | 数量 |","|---|---:|"])
            for value,count in sorted(info[key].items()):
                lines.append(f"| {value} | {count} |")
            lines.append("")
        if "missing_from_images" in info:
            lines.append(f"清单缺影像 {info['missing_from_images']}，影像未列入名单 {info['not_in_roster']}，名单重复 {info['roster_duplicates']}。")
        if info.get("roster_unreadable"):
            lines.append("名单编码无法读取。")
    lines.append("无匹配文件请查 unmatched.csv 和 unmatched_headers.csv。请勿外传逐人清单。")
    if meta["problems"]:
        lines.append("至少一个队列未完成，查看工作站日志。")
    atomic_text(root/"scan_summary.md","\n".join(lines)+"\n")


def main():
    os.umask(0o077)
    signal.signal(signal.SIGTERM,request_stop)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-3mm",action="store_true",dest="alternative",help="仅 组 B 独立 3 mm 敏感性批次")
    ap.add_argument("mode",choices=["scan","trial","extract"])
    for k in ["config","out","reference"]:
        ap.add_argument("--"+k,required=True,type=Path)
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate(cfg,args.alternative)
    root=args.out
    first, second = cohort_keys(cfg)
    for name in (first, second):
        if cfg[name].get("enabled"):
            source=Path(cfg[name]["root"]).expanduser().resolve()
            if root.resolve().is_relative_to(source) or source.is_relative_to(root.resolve()):
                raise ValueError("输出目录不得与任何输入树嵌套")
    root.mkdir(parents=True,exist_ok=True)
    meta=root/"run.json"
    data=dict(mode=args.mode,
              config_sha256=digest(args.config),code=hashlib.sha256("".join(digest(Path(p)) for p in
                (__file__,ops.__file__,coverage_summary.__file__,base/"scripts/configure.py")).encode()).hexdigest(),
              metric_mode=cfg["metric_mode"],thresholds_ml=cfg["thresholds_ml"],
              reference=digest(args.reference),started=datetime.now(timezone.utc).isoformat(),
              status="started",cohorts={})
    data[second + "_mm"] = cfg[second + "_mm"] if cfg[second]["enabled"] else None
    if meta.exists():
        old=json.loads(meta.read_text(encoding="utf8"))
        if old.get('status')=='complete':
            raise ValueError('已成功完成的输出目录不可复写')
        if any(data[k]!=old.get(k) for k in ("mode","config_sha256","code","reference")):
            raise ValueError("配置、程序或模板有更新，请启动新任务以保留旧结果")
    dump(meta,data)
    dump(root/"config.snapshot.json", cfg)
    ref=Reference(args.reference)
    if str(ref.data["version"])!=cfg["template"]["version"]:
        raise ValueError("配置与 HCPA 模板版本不一致")
    problems=[]
    for cohort in (first, second):
        opts={**cfg[cohort], "metric_mode":cfg["metric_mode"],
              "thresholds_ml":cfg["thresholds_ml"], "trial_people":cfg["trial_people"]}
        if opts.get("enabled") is not True:
            continue
        # 本参数只约束 组 B。组 A 读取原始目录并继续执行原影像质控。
        opts["source_mm"]=cfg[second + "_mm"] if cohort==second else None
        try:
            if args.mode!="scan" and opts.get("space") not in spaces:
                raise ValueError("请先确认配准模板，设置 space 后再提取")
            token=hashlib.sha256((data["code"]+data["reference"]+data["config_sha256"]+cohort).encode()).hexdigest()
            summary=process(cohort,opts,ref,root/cohort,args.mode,token)
            data["cohorts"][cohort]=summary
            if not summary["status"].get("header_ok" if args.mode=="scan" else "ok"):
                problems.append(cohort+" 没有可用数据，见 summary.json 和 unmatched.csv")
        except InterruptedError:
            data.update(status="stopped")
            dump(meta,data)
            return 143
        except (ValueError,OSError,KeyError,re.error) as ex:
            problems.append(cohort+" "+str(ex))
        dump(meta,data)
    if not data["cohorts"] and not problems:
        problems.append("没有启用的队列")
    data.update(status="failed" if problems else "complete",problems=problems)
    dump(meta,data)
    if args.mode=="scan":
        scan_report(data, root)
    if not problems and args.mode=="extract":
        try:
            output=root/"coverage"
            if output.exists():
                output=root/("coverage-"+datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
            coverage_summary.run(root,output)
            data["coverage"]=output.name
            print("已写入影像阈值统计",output/"summary.md",flush=True)
        except Exception as e:
            data.update(status="failed",problems=[str(e)])
            dump(meta,data)
            raise
        dump(meta,data)
    for issue in problems:
        print(issue,file=sys.stderr)
    return 2 if problems else 0


if __name__=="__main__":
    sys.exit(main())
