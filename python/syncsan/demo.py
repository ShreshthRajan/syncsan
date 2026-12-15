"""Build and check the two-block example shipped with the wheel."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from .cli import SRC, build, tool_path


def detect_arch():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True, timeout=15,
    )
    devices = {line.strip().replace(".", "") for line in output.splitlines() if line.strip()}
    if len(devices) != 1:
        raise ValueError("specify the target GPU with --arch, e.g. --arch 90 for H100")
    return devices.pop()


def check_result(result, fixed):
    if result.returncode:
        raise ValueError(f"example exited with status {result.returncode}")
    reports = re.findall(r"^syncsan: 1 instrumented launches, (\d+) distinct racing instruction pairs "
                         r"\(\d+ race records\), 0 accesses untracked \(shadow full\)$", result.stdout, re.M)
    if len(reports) != 1 or result.stdout.count("instrumented launches") != 1:
        raise ValueError("expected one instrumented launch with full shadow coverage")
    if "syncsan: WARNING" in result.stdout:
        raise ValueError("instrumentation warning; check the report above")
    if "sum = 32896 (expected 32896): correct" not in result.stdout:
        raise ValueError("missing the expected sum")
    if fixed and int(reports[0]):
        raise ValueError("unexpected race report after the fence")
    if not fixed and (not int(reports[0]) or "syncsan: RACE" not in result.stdout):
        raise ValueError("expected a race report on the original kernel")


def demo(arch):
    try:
        arch = arch or detect_arch()
        if not re.fullmatch(r"[0-9]{2,3}[af]?", arch) or int(arch.rstrip("af")) < 75:
            raise ValueError("expected a CUDA architecture of 75 or newer, e.g. --arch 90")
        # Reconfigure even if a previous build targeted another GPU.
        build(arch)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SYNCSAN_")}
        env.update(LD_PRELOAD=str(tool_path().resolve()), NOBANNER="1", ACK_CTX_INIT_LIMITATION="1")
        with tempfile.TemporaryDirectory(prefix="syncsan-demo-") as tmp:
            for fixed in (False, True):
                exe = Path(tmp) / ("fixed" if fixed else "handoff")
                print("\nAfter adding __threadfence():" if fixed else "\nBefore the fence:", flush=True)
                subprocess.run(["nvcc", f"-arch=sm_{arch}", "-lineinfo", *(["-DFIXED"] if fixed else []),
                                str(SRC.parent / "handoff.cu"), "-o", str(exe)], check=True, timeout=120)
                result = subprocess.run([str(exe)], env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, timeout=60)
                print(result.stdout, end="", flush=True)
                check_result(result, fixed)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"syncsan demo: {error}", file=sys.stderr)
        return 1
    print("Both sums were correct. Only the original kernel reported a race.\n"
          "Next, run: syncsan run -- <your command>")
    return 0
