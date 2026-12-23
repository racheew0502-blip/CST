"""下载公共空间变换，或用已安装的环境和本地构建器准备参考文件。"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

base = Path(__file__).resolve().parents[1]
config = base / "config"
offline = base / "offline"
spec = json.loads((config / "transform.json").read_text("utf8"))
xfm = offline / spec["file"]
ref = offline / "hcpa.npz"


def check_hash(path, expected):
    # 支持系统 Python 3.8，按块读取大文件。
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA256 校验失败，保留原文件供核查 {path}")


def download_git(background=False):
    # 在独立缓存中按需获取各层的数据，不改变代码仓库的分支和历史。
    remote = spec["git"]
    delays = (3, 6, 15, 30, 60, 120, 180, 300) if background else (3, 6)
    cache = offline / ".xfm-git-v1"
    if cache.is_symlink():
        raise ValueError("请核对 Git 缓存目录")
    with tempfile.TemporaryDirectory(dir=offline) as tmp:
        if not cache.exists():
            checkout = Path(tmp) / "cache"
            subprocess.run([
                "git", "clone", "--bare", "--depth=1", "--single-branch", "--no-tags",
                "--filter=blob:none", "--branch", remote["tag"], remote["url"], str(checkout),
            ], check=True)
            checkout.rename(cache)
        git = ["git", f"--git-dir={cache}"]
        head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        url = subprocess.check_output(git + ["config", "--local", "remote.origin.url"], text=True).strip()
        if head != remote["commit"] or url != remote["url"]:
            raise ValueError(f"变换缓存的版本或来源不一致，请核对 {cache}")
        # 已下载的块保存在 Git 对象库中。重试时重新拼接，保留原有 HTTP 断点。
        assembled = Path(tmp) / xfm.name
        count = remote["blocks"]
        with assembled.open("xb") as stream:
            for i in range(count):
                print(f"Git 读取空间变换 {i + 1}/{count}", flush=True)
                # 每块最多约 8.1 MiB。整块读取成功才写入，重试不会重复拼接。
                for attempt in range(len(delays) + 1):
                    try:
                        block = subprocess.check_output(git + ["cat-file", "blob", f"{head}:xfm.{i:02d}"])
                        break
                    except subprocess.CalledProcessError as error:
                        if attempt == len(delays):
                            action = "xfm-bg" if background else "xfm git"
                            raise ValueError(f"已保留 Git 缓存，可重新运行 bash run.sh {action}") from error
                        print(f"第 {i + 1} 块读取失败，{delays[attempt]} 秒后重试", flush=True)
                        time.sleep(delays[attempt])
                stream.write(block)
        check_hash(assembled, spec["sha256"])
        os.link(assembled, xfm)


def download(source, background=False):
    partial = xfm.with_suffix(".h5.part")
    if xfm.is_symlink() or partial.is_symlink():
        raise ValueError("目标为符号链接，请核查 offline 目录")
    if not xfm.exists() and source == "git":
        download_git(background)
    elif not xfm.exists():
        if not partial.exists() or partial.stat().st_size < spec["bytes"]:
            url = spec[source] + spec["file"]
            print("正在下载", url, flush=True)
            subprocess.run([
                "curl", "-fL", "--proto", "=https", "--proto-redir", "=https",
                "--connect-timeout", "20", "--retry", "3", "--speed-limit", "512",
                "--speed-time", "120", "-C", "-", "-o", str(partial), url,
            ], check=True)
        check_hash(partial, spec["sha256"])
        # 不覆盖同时出现的已有文件。
        os.link(partial, xfm)
        partial.unlink()
    check_hash(xfm, spec["sha256"])
    print("SHA256 OK", spec["sha256"], xfm)


def array_digest(arrays):
    # 比对解压后的全部数组，避免受 ZIP 封装或压缩器版本差异影响。
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = arrays[key]
        digest.update(str((key, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def verify(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        actual = array_digest(archive)
    if actual != spec["arrays_sha256"]:
        raise ValueError("参考数组与基准不一致，请检查构建环境及分区，暂停提取")


def grid_coordinates(ijk, xyz):
    """仅用于已固定的 TemplateFlow 文件和目标网格上的整数采样点。"""
    import numpy as np

    # 以下偏移来自此 HDF5 文件的连续未压缩数据集。独立锁定原文件，
    # 即使配置换版，也绝不能将此布局套用到其他变换文件。
    check_hash(xfm, "2e3869a07b96aec406e0419ca2e434afc54882d37cc212b933b139d1b63a4dfe")
    # TransformGroup/1 的中心、仿射参数及 TransformGroup/2 的网格参数。
    center = np.fromfile(xfm, dtype="<f8", offset=8384, count=3)
    params = np.fromfile(xfm, dtype="<f8", offset=8408, count=12)
    matrix, translation = params[:9].reshape(3, 3), params[9:]
    grid = np.fromfile(xfm, dtype="<f8", offset=8520, count=18)
    if not np.array_equal(grid, [193, 229, 193, 96, 132, -78, 1, 1, 1,
                                 -1, 0, 0, 0, -1, 0, 0, 0, 1]):
        raise ValueError("变换文件网格不匹配")
    # ITK 位移向量按 x 最快排列。RAS 转为 LPS 后先加位移，再绕中心应用仿射。
    field = np.memmap(xfm, dtype="<f8", mode="r", offset=14600, shape=(193, 229, 193, 3))
    sign = np.array([-1., -1., 1.])
    points = xyz.astype(np.float64) * sign + field[tuple(ijk.T[::-1])]
    mapped = (points - center) @ matrix.T + center + translation
    return (mapped * sign).astype(np.float32)


def finalize_build(raw, checked):
    """仅处理新生成的临时文件。已安装的参考表始终只读校验。"""
    import numpy as np

    with np.load(raw, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("参考文件含重复数组")
        arrays = dict(archive)
    if array_digest(arrays) == spec["arrays_sha256"]:
        os.link(raw, checked)
        return
    previous = arrays.pop("nlin6", None)
    if previous is None or array_digest(arrays) != spec["without_nlin6_sha256"]:
        raise ValueError("坐标以外的数组不一致或缺少 nlin6，暂停安装，请检查分区和环境")
    if (previous.shape != arrays["xyz"].shape or previous.dtype.str != "<f4"
            or not np.isfinite(previous).all()):
        raise ValueError("nlin6 坐标格式或数值异常，暂停安装")
    print("仅 nlin6 不一致，使用已校验变换以双精度重新计算坐标。", flush=True)
    arrays["nlin6"] = grid_coordinates(arrays["ijk"], arrays["xyz"])
    delta = np.max(np.abs(arrays["nlin6"] - previous))
    print(f"原始和重算坐标的最大分量差 {delta:.9g} mm，正在核对完整数组。", flush=True)
    if array_digest(arrays) != spec["arrays_sha256"]:
        raise ValueError("重算后仍与完整基准不一致，暂停安装")
    with checked.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    verify(checked)


def interpreter(name):
    # 可传入绝对路径或已有环境名称，不安装软件，不修改共享环境。
    if os.path.isabs(name):
        return name
    return subprocess.check_output([
        "conda", "run", "-n", name, "python", "-IB", "-c",
        "import sys; print(sys.executable)"
    ], text=True).strip().splitlines()[-1]


def prepare(args):
    if (offline / "runtime.tar.gz").exists():
        raise ValueError("当前项目已有离线环境，请使用 setup 或在独立目录中准备")
    analysis = interpreter(args.analysis)
    local = config / "python.local"
    if not os.path.isabs(analysis) or not os.access(analysis, os.X_OK):
        raise ValueError("请检查分析环境解释器")
    if local.is_symlink() or (local.exists() and local.read_text("utf8").strip() != analysis):
        raise ValueError("已有不同的解释器配置，请核对 config/python.local")
    subprocess.run([analysis, "-IB", "-c",
                    "from hashlib import file_digest; import numpy,scipy,nibabel,PIL"], check=True)
    check_hash(xfm, spec["sha256"])
    if ref.is_symlink():
        raise ValueError("请检查参考文件链接")
    if not ref.exists():
        legacy = args.previous.expanduser().resolve()
        builder = legacy / "tools/build_reference.py"
        check_hash(builder, spec["builder_sha256"])
        check_hash(legacy / "config/reference.json", spec["settings_sha256"])
        atlas = args.atlas.expanduser().resolve()
        if not (atlas / "data/HCPA").is_dir():
            raise ValueError("请指定本地 pyLesionLoad 根目录")
        with tempfile.TemporaryDirectory(dir=offline) as tmp:
            item = Path(tmp) / ref.name
            checked = Path(tmp) / "checked.npz"
            print("正在构建参考文件，未访问病例目录。", flush=True)
            subprocess.run([interpreter(args.build), "-IB", str(builder), str(atlas),
                            str(xfm), str(item)], check=True)
            subprocess.run([analysis, "-IB", __file__, "_finalize", str(item), str(checked)], check=True)
            os.link(checked, ref)
    subprocess.run([analysis, "-IB", __file__, "verify"], check=True)
    if not local.exists():
        with local.open("x", encoding="utf8") as stream:
            stream.write(analysis + "\n")
    print("REFERENCE OK", ref, flush=True)
    print("可运行 bash run.sh test。分析前请另行核对本机私有配置。")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fetch = sub.add_parser("xfm")
    fetch.add_argument("source", choices=("release", "source", "git"), nargs="?", default="release")
    fetch.add_argument("--wait", action="store_true", help="等待正在运行的下载或模板准备完成")
    build = sub.add_parser("prepare")
    build.add_argument("previous", type=Path)
    build.add_argument("build", help="模板环境名或 Python 绝对路径")
    build.add_argument("analysis", help="分析环境名或 Python 绝对路径")
    build.add_argument("atlas", nargs="?", type=Path, default=Path.home() / "pyLesionLoad")
    sub.add_parser("verify").add_argument("path", nargs="?", type=Path, default=ref)
    finalize = sub.add_parser("_finalize")
    finalize.add_argument("raw", type=Path)
    finalize.add_argument("checked", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.path)
        return
    if args.action == "_finalize":
        finalize_build(args.raw, args.checked)
        return
    offline.mkdir(exist_ok=True)
    with (offline / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.action != "xfm" or not args.wait:
                raise ValueError("已有下载或准备任务在运行，请稍后再试") from None
            print("等待已有任务释放锁，随后复用缓存或校验已下载文件。", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "xfm":
            download(args.source, background=args.wait)
        else:
            prepare(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"准备失败 {error}")
