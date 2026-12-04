"""The 34 AI-written kernels of cases.tsv under syncsan 0.11.1 (PyPI) on Modal, one case per call, one GPU type per launch.

Per case: the source's own check.py natively (also the compile), then under syncsan (LD_PRELOAD on python only,
SYNCSAN_KERNEL=<the synchronizing kernel>), then SYNCSAN_ADVERSARIAL=1 and =control when pairs appear. Same steps as
daytona/ai_kernels.sh. The local loop stops launching cases once the estimated spend passes --max-dollars.

    SYNCSAN_GPU=RTX-PRO-6000 modal run reproduce/ai_kernels/modal/modal_aik.py \
        --cases 1,5,6 [--max-dollars 11] [--nat-t 600] [--san-t 900]      (from the repo root)

Logs: reproduce/ai_kernels/results_modal/<gpu>_<timestamp>/<case>/.
"""
import json
import os
import pathlib
import subprocess
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
AIK = HERE.parent
GPU = os.environ.get("SYNCSAN_GPU", "RTX-PRO-6000")
ARCH = {"RTX-PRO-6000": "120", "H100": "90", "B200": "100"}[GPU]
RATE = {"RTX-PRO-6000": 3.39, "H100": 4.29, "B200": 7.49}[GPU] + 4 * 0.0472 + 32 * 0.008   # GPU + 4 cores + 32 GiB, $/h
TAL = f"{ARCH[:-1]}.{ARCH[-1]}"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "bzip2", "build-essential", "g++-14")
    .pip_install("cmake>=3.29", "ninja", "numpy", "pyyaml", "einops", "hypothesis", "setuptools", "wheel")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("syncsan==0.11.1")
    .env({"CUDA_HOME": "/usr/local/cuda", "SYNCSAN_HOME": "/opt/syncsan", "TORCH_CUDA_ARCH_LIST": TAL, "MAX_JOBS": "4"})
    .run_commands(f"syncsan build --arch {ARCH} 2>&1 | tail -3 && ls -la $(syncsan where)")
    .add_local_file(HERE / "sitecustomize.py", "/opt/site/sitecustomize.py", copy=True)
    .add_local_dir(AIK, "/work/aik", copy=True, ignore=["results_modal", "survey", "modal/__pycache__"])
    .run_commands("python /work/aik/modal/prep.py /work/aik /work/runs > /dev/null && ls /work/runs | wc -l")
)
app = modal.App(f"syncsan-aik-{ARCH}", image=image)


def sh(cmd, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout + 60, executable="/bin/bash")
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = 124, (e.stdout or b"").decode(errors="replace") + (e.stderr or b"").decode(errors="replace")
    if len(out) > 3_000_000:
        out = out[:2_500_000] + f"\n[... {len(out) - 3_000_000} bytes cut ...]\n" + out[-500_000:]
    return rc, f"$ {cmd}\n[exit {rc} after {time.time() - t0:.0f} s]\n{out}"


def verdict(out):
    v = next((l for l in out.splitlines() if l.startswith(("PASS", "FAIL", "GRADER ERROR"))), None)
    races = out.count("syncsan: RACE")
    tail = [l for l in out.splitlines() if "instrumented launches" in l or l.startswith("syncsan: ADVERSARIAL")]
    return f"{(v or 'no verdict: ' + (out.strip().splitlines() or [''])[-1])[:160]} | RACE {races} | {' / '.join(tail)[:400]}"


@app.function(gpu=GPU, cpu=4, memory=32768, timeout=50 * 60)
def run_case(n: int, nat_t: int, san_t: int, extra_env: str, nat_reps: int = 1, force: bool = False, basic: bool = False) -> dict:
    case = open(f"/work/runs/{n}/CASE").read() if os.path.exists(f"/work/runs/{n}/CASE") else \
        open(f"/work/runs/{n}/problems/p/CASE").read()
    _, bench, file, ker, pdir, graded, sync = case.strip().split("\t")
    w = f"/work/runs/{n}" + ("/problems/p" if bench == "hard" else "")
    logs, summary = {}, [f"{n} {file} kernel={ker} sync={sync} graded_on={graded}"]
    base = f"cd {w} && export PYTHONPATH=/opt/site TORCH_EXTENSIONS_DIR=/work/ext/{n} &&"
    san = f"LD_PRELOAD=$(syncsan where) SYNCSAN_VERBOSE=1 SYNCSAN_KERNEL={ker} {extra_env}"
    def step(name, cmd, t):
        rc, out = sh(f"{base} timeout -k 20 {t} {cmd}", t)
        logs[name] = out
        summary.append(f"{name}: rc {rc} {out.splitlines()[1]} | {verdict(out)}")
        print(f"=== {n} {summary[-1]}", flush=True)
        return out
    if basic:   # the graded-random-cache seeds only (check.py as before the attention-sensitive cases were added)
        print(sh(f"cd {w} && sed -i 's/^ATTENTION_SEEDS = .*/ATTENTION_SEEDS = ()/' shapes.py && grep -n ATTENTION_SEEDS shapes.py", 30)[1])
        summary.append("check: GRADING_SEEDS only (ATTENTION_SEEDS emptied)")
    if n == 1 or os.environ.get("AIK_GPUINFO"):
        print(sh("nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader; "
                 "python -c 'import torch;print(torch.__version__, torch.version.cuda)'; nvcc --version | tail -1", 60)[1])
    ok = 0
    for i in range(nat_reps):
        out = step("native" if i == 0 else f"native{i + 1}", "python check.py", nat_t)
        ok += "\nPASS" in out or out.startswith("PASS")
    if nat_reps > 1:
        summary.append(f"native passes: {ok}/{nat_reps}")
    if not ok and not force:
        return {"summary": summary, "logs": logs}
    out = step("syncsan", f"env {san} python check.py", san_t)
    if "syncsan: RACE" in out:
        for m in ("1", "control"):
            step(f"adv_{m}", f"env {san} SYNCSAN_ADVERSARIAL={m} python check.py", san_t)
    return {"summary": summary, "logs": logs}


@app.function(gpu=GPU, cpu=4, memory=32768, timeout=15 * 60)
def debug(cmd: str) -> str:
    return sh(f"export PYTHONPATH=/opt/site && {cmd}", 600)[1]


@app.local_entrypoint()
def main(cases: str = "", dbg: str = "", nat_reps: int = 1, force: bool = False, basic: bool = False, max_dollars: float = 11.0, spent: float = 0.0, nat_t: int = 600, san_t: int = 900, extra_env: str = "",
         tag: str = ""):
    if dbg:
        print(debug.remote(dbg)[-20000:]); return
    out = AIK / "results_modal" / time.strftime(f"{GPU}{'_' + tag if tag else ''}_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    worst = (nat_reps * nat_t + 3 * san_t + 240) / 3600 * RATE
    log = []
    for n in [int(c) for c in cases.split(",") if c]:
        if spent + worst > max_dollars:
            log.append(f"{n}: not run, estimated spend ${spent:.2f} + worst case ${worst:.2f} > ${max_dollars}"); print(log[-1]); break
        t0 = time.time()
        try:
            r = run_case.remote(n, nat_t, san_t, extra_env, nat_reps, force, basic)
        except Exception as e:
            r = {"summary": [f"{n}: call failed: {type(e).__name__}: {e}"[:300]], "logs": {}}
        dt = time.time() - t0
        spent += dt / 3600 * RATE
        d = out / str(n); d.mkdir(exist_ok=True)
        for name, text in r["logs"].items():
            (d / f"{name}.log").write_text(text)
        log += r["summary"] + [f"  [{dt:.0f} s, estimated spend so far ${spent:.2f}]"]
        (out / "SUMMARY.txt").write_text("\n".join(log) + "\n")
        print("\n".join(r["summary"]) + f"\n  [{dt:.0f} s, ${spent:.2f}]", flush=True)
    (out / "SUMMARY.txt").write_text("\n".join(log) + f"\nestimated spend ${spent:.2f} at ${RATE:.2f}/h\n")
