"""用临时目录和模拟命令验证后台互斥、意外中断、停止和恢复。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

script = Path(__file__).resolve().parents[1] / "scripts" / "jobs.py"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux 使用 flock 和新会话")
class JobTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="test jobs ")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.record = self.path / "smoke/status.json"
        self.environment = os.environ.copy()

    def command(self, action, *extra, expect=0):
        result = subprocess.run(
            [sys.executable, str(script), action, "--state", str(self.path),
             "--job", "smoke", *extra], env=self.environment,
            cwd=self.path, text=True, capture_output=True, timeout=8)
        self.assertEqual(result.returncode, expect, result.stdout + result.stderr)
        return result.stdout

    def wait_for(self, state):
        for _ in range(130):
            rec = json.loads(self.record.read_text())
            if rec["status"] == state:
                return rec
            time.sleep(0.06)
        self.fail(str(rec))

    def test_resume_stop_duplicate(self):
        self.command("status", expect=3)
        child = (
            "from pathlib import Path\nimport time, os, signal, sys\n"
            "assert os.getsid(0) == os.getppid()\n"
            "if Path('resume').exists(): print('restored'); sys.exit(0)\n"
            "def checkpoint(*_): Path('resume').touch(); sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, checkpoint)\n"
            "Path('ready').touch()\ntime.sleep(16)\n")
        args = ["--", sys.executable, "-c", child]
        self.command("start", *args)
        first = self.wait_for("running")
        for _ in range(80):
            if (self.path / "ready").exists():
                break
            time.sleep(0.04)
        self.assertTrue((self.path / "ready").exists())
        self.command("start", *args, expect=2)
        self.command("configure", "--", sys.executable, "-c", "pass", expect=2)
        self.assertIn("running", self.command("status"))
        self.command("stop")
        self.wait_for("stopped")
        self.command("resume")
        rec = self.wait_for("success")
        self.assertNotEqual(rec["log"], first["log"])
        self.assertIn("restored", self.command("status"))
        self.command("resume", expect=2)
        self.command("configure", "--", sys.executable, "-c", "pass")

    def test_lost_worker_without_pid_signals(self):
        # 模拟进程意外结束，仅遗留陈旧的运行标志，不能对旧 PID 发信号。
        self.command("start", "--", sys.executable, "-c", "pass")
        rec = self.wait_for("success")
        rec.update(status="running", pid=os.getpid())
        self.record.write_text(json.dumps(rec))
        self.assertIn("interrupted", self.command("status", expect=1))
        self.command("resume")
        self.wait_for("success")

    def test_failure(self):
        self.command("start", "--", sys.executable, "-c", "raise SystemExit(7)")
        self.assertEqual(self.wait_for("failed")["exit_code"], 7)
        self.command("status", expect=1)
        self.command("start", "--", "./missing")
        self.assertEqual(self.wait_for("failed")["exit_code"], 127)

    def test_fake_queue(self):
        # 模拟队列延迟，验证排队期间不会重复提交或误发信号至其他任务。
        self.environment["PATH"] = str(self.path) + os.pathsep + self.environment["PATH"]
        body = 'while [ "$1" != "--wrap" ]; do shift; done\nprintf "%s\\n" "$2" > run\necho 123'
        for name, code in [("sbatch", body), ("squeue", "echo pending")]:
            fake = self.path / name
            fake.write_text("#!/bin/sh\n" + code + "\n")
            fake.chmod(0o700)
        self.command("start", "--backend", "slurm", "--", sys.executable, "-c",
                     "raise SystemExit(9)")
        self.assertIn("queued", self.command("status"))
        self.command("start", "--", sys.executable, "-c", "pass", expect=2)
        self.command("stop")
        subprocess.run(["sh", "run"], cwd=self.path, check=True, timeout=6)
        self.wait_for("stopped")

    def test_queue_executes_command(self):
        self.environment["PATH"] = str(self.path) + os.pathsep + self.environment["PATH"]
        script = self.path / "sbatch"
        script.write_text("#!/bin/sh\nwhile [ \"$1\" != \"--wrap\" ]; do shift; done\n"
                          "printf '%s\\n' \"$2\" > run\necho 321\n")
        script.chmod(0o700)
        self.command("start", "--backend", "slurm", "--", sys.executable, "-c",
                     "from pathlib import Path; Path('marker').touch()")
        subprocess.run(["sh", "run"], cwd=self.path, check=True, timeout=6)
        self.assertEqual(self.wait_for("success")["job_id"], "321")
        self.assertTrue((self.path / "marker").exists())


if __name__ == "__main__":
    unittest.main()
