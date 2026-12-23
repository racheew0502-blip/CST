"""Linux 影像任务提交与安全停止。命令按参数数组保存。"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import time


active = {"starting", "queued", "running", "stopping"}
labels = dict(starting="正在启动", queued="等待调度", running="运行中",
              stopping="等待安全停止", stopped="已停止", success="命令成功退出",
              failed="执行失败", interrupted="监护进程意外退出")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextlib.contextmanager
def lock(path: Path, wait: bool = True):
    # control.lock 串行化状态读写，worker.lock 在分析进程存活期间一直保持。
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield handle.fileno()


def read(work: Path) -> dict:
    try:
        return json.loads((work / "status.json").read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}


def extract_marker(command: list[str]) -> str | None:
    if "extract" in command and "--out" in command and any(Path(x).name == "imaging.py" for x in command):
        return "latest-extract-3mm" if any(x.startswith("--") and x.endswith("-3mm") for x in command) else "latest-extract"
    return None


def write(work: Path, record: dict, status: str, **fields) -> None:
    record.update(fields, status=status, updated=now())
    marker = extract_marker(record["command"])
    # 状态查询和互斥仍然共用 pipeline。保留两批独立的最近全量状态，避免其他任务覆盖。
    for name in ([marker, "status"] if marker else ["status"]):
        tmp = work / ("." + name + ".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        tmp.replace(work / (name + ".json"))


def busy(work: Path) -> bool:
    try:
        with lock(work / "worker.lock", False):
            return False
    except BlockingIOError:
        return True


def refresh(work: Path, rec: dict) -> None:
    if rec.get("status") not in active or busy(work):
        return
    if rec["backend"] == "slurm":
        # 不依据登录节点的 PID 判断计算节点存活。查询失败也不自动重投。
        try:
            result = subprocess.run(["squeue", "-h", "--name", rec["queue_name"], "-o", "%j"],
                                    text=True, capture_output=True, timeout=12)
        except (OSError, subprocess.TimeoutExpired):
            print("暂不能查询 squeue，请查看调度器状态。")
            return
        if result.returncode or result.stdout.strip() or busy(work):
            return
    write(work, rec, "interrupted")


def describe(rec: dict) -> None:
    print(f"{rec['job']}  {labels[rec['status']]} ({rec['status']})  "
          f"PID={rec.get('pid')}  Slurm={rec.get('job_id')}  退出码={rec.get('exit_code')}")
    print(f"日志  {rec['log']}")
    if "--out" in rec["command"]:
        print("输出  " + rec["command"][rec["command"].index("--out") + 1])
    if rec.get("error"):
        print("错误  " + rec["error"])
    try:
        with Path(rec["log"]).open("rb") as log:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 2048))
            print(log.read().decode("utf8", errors="replace").strip().split("\n")[-1])
    except FileNotFoundError:
        pass


def submit(work: Path, job: str, backend: str, command: list[str], cwd: str) -> int:
    token = secrets.token_hex(8)
    log = work / (time.strftime("%Y%m%d-%H%M%S") + "-" + token + ".log")
    rec = dict(job=job, token=token, backend=backend, command=command, cwd=cwd,
               log=str(log), submitted=now(), pid=None, exit_code=None, job_id=None,
               queue_name="cst-" + token)
    runner = [sys.executable, "-IBu", str(Path(__file__).resolve()), "_run", str(work), token]
    marker = extract_marker(command)
    if marker:
        # 登记提交目标，即使在调度前失败，任务 06、14 也不能复用更早的结果。
        tmp = work / ("." + marker + ".txt.tmp")
        tmp.write_text(command[command.index("--out")+1], encoding="utf8")
        tmp.replace(work / (marker + ".txt"))
    if any(Path(arg).name == "coverage_summary.py" for arg in command):
        # 在提交锁内复查，防止另一窗口刚刚更新了最新提取任务。
        for flag, mode in (("--inputs", "coverage-input"), ("--alternative", "coverage-input3")):
            if flag not in command:
                continue
            result = subprocess.run([sys.executable, "-IB", str(Path(__file__).with_name("configure.py")), mode],
                                    text=True, stdout=subprocess.PIPE)
            if result.returncode or result.stdout.strip() != command[command.index(flag) + 1]:
                raise RuntimeError("统计所用全量记录已变化或不完整，请核对最近一次全量提取。")
    try:
        with log.open("xb") as out:
            if backend == "local":
                with lock(work / "worker.lock", False) as lease:
                    # 通过继承文件描述符跨越提交至后台启动的时间窗。
                    proc = subprocess.Popen(runner + [str(lease)], start_new_session=True,
                                            stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                            pass_fds=(lease,), cwd=cwd)
                    write(work, rec, "starting", supervisor=proc.pid)
            else:
                result = subprocess.run(
                    ["sbatch", "--parsable", "--job-name", rec["queue_name"],
                     "--output", str(log), "--error", str(log), "--open-mode=append",
                     "--chdir", cwd, "--wrap", "exec " + shlex.join(runner)],
                    text=True, capture_output=True, check=False)
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or "sbatch 提交失败")
                write(work, rec, "queued", job_id=result.stdout.strip().split(";")[0])
    except (OSError, RuntimeError) as exc:
        write(work, rec, "failed", error=str(exc))
        raise
    describe(rec)
    return 0


def worker(work: Path, token: str, inherited: int | None) -> int:
    stop = False

    def request_stop(*_) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    guard = (lock(work / "worker.lock", False) if inherited is None
             else contextlib.nullcontext(inherited))
    with guard as lease:
        with lock(work / "control.lock"):
            rec = read(work)
            if rec.get("token") != token or rec.get("status") not in active:
                return 2
            if rec["status"] == "stopping" or stop:
                write(work, rec, "stopped", finished=now())
                (work / (token + ".stop")).unlink(missing_ok=True)
                return 0
            try:
                proc = subprocess.Popen(rec["command"], cwd=rec["cwd"], pass_fds=(lease,),
                                        stdin=subprocess.DEVNULL,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1"})
            except OSError as exc:
                write(work, rec, "failed", finished=now(), exit_code=127, error=str(exc))
                print(f"分析入口启动失败  {exc}")
                return 127
            write(work, rec, "running", started=now(), pid=proc.pid, supervisor=os.getpid())
        sent = False
        while True:
            try:
                code = proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if not sent and (stop or (work / (token + ".stop")).exists()):
                    # 仅由监护父进程给自己的直属子进程发一次 SIGTERM。绝不按保存的 PID 杀进程。
                    proc.terminate()
                    sent = True
        with lock(work / "control.lock"):
            state = "stopped" if sent or stop else ("success" if code == 0 else "failed")
            write(work, rec, state, exit_code=code, finished=now())
            (work / (token + ".stop")).unlink(missing_ok=True)
        return code if code >= 0 else 128 - code


def control(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "resume", "stop", "status", "configure"])
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--job", required=True)
    parser.add_argument("--backend", choices=["local", "slurm"])
    split = argv.index("--") if "--" in argv else len(argv)
    args, command = parser.parse_args(argv[:split]), argv[split + 1:]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.job):
        parser.error("非法任务名称")
    if (args.action in ("start", "configure")) != bool(command):
        parser.error("仅 start 或 configure 需要 -- 及程序参数")
    work = args.state.resolve() / args.job
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    if work.is_symlink() or work.stat().st_uid != os.getuid():
        raise RuntimeError("请使用本账户独享的状态目录")
    with lock(work / "control.lock"):
        rec = read(work)
        refresh(work, rec)
        if not rec and args.action not in ("start", "configure"):
            print("尚未提交该任务。")
            return 3
        if args.action == "status":
            describe(rec)
            return int(rec["status"] in {"failed", "interrupted"})
        if args.action == "stop":
            if rec["status"] in active:
                (work / (rec["token"] + ".stop")).touch()
                write(work, rec, "stopping")
            describe(rec)
            return 0
        if rec.get("status") in active or busy(work):
            print("已有同名任务在运行或排队，请先检查状态。")
            return 2
        if args.action == "configure":
            return subprocess.run(command, check=False).returncode
        if args.action == "resume":
            if rec["status"] == "success":
                print("任务已经成功退出。若需再次执行请使用 start。")
                return 2
            if any(Path(arg).name == "coverage_summary.py" for arg in rec["command"]):
                task = "14" if "--alternative" in rec["command"] else "06"
                print(f"保留先前统计目录，请重新选择任务 {task} 校验最新全量结果并创建新目录。")
                return 2
            return submit(work, args.job, args.backend or rec["backend"], rec["command"], rec["cwd"])
        return submit(work, args.job, args.backend or "local", command, os.getcwd())


if __name__ == "__main__":
    os.umask(0o077)
    try:
        if sys.argv[1:2] == ["_run"]:
            sys.exit(worker(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) == 5 else None))
        sys.exit(control(sys.argv[1:]))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"任务管理失败  {exc}", file=sys.stderr)
        sys.exit(1)
