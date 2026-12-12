"""No GPU allocations. A contending CLI must exit before initializing HIP."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(binary, root, fd=None):
    env = dict(os.environ, BOBLAB_GPU_DIR=str(root))
    if fd is not None:
        env["BOBLAB_GPU_FD"] = str(fd)
    result = subprocess.run([binary, "--load-weights", "--model-dir", str(root / "absent")],
                            env=env, timeout=10, pass_fds=() if fd is None else (fd,),
                            capture_output=True, text=True)
    if result.returncode != 75 or "Shared GPU busy" not in result.stderr:
        raise AssertionError((result.returncode, result.stderr[-200:]))


if __name__ == "__main__":
    binary = sys.argv[1] if len(sys.argv) > 1 else "build/qwen4_server"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        check(binary, root)
        for name in ["compute.lock", "music.request"]:
            (root / name).touch()
        for name in ["compute.lock", "music.request"]:
            with (root / name).open("r+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                check(binary, root)
        with (root / "compute.lock").open("r+") as unlocked, (root / "music.request").open() as wrong:
            check(binary, root, unlocked.fileno())
            check(binary, root, wrong.fileno())
        print("GPU and music contention, bad inherited descriptor and missing-lock checks passed")
