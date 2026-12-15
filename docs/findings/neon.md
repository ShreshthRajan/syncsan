# Neon: a norm still in use

The [Nov 19 KernelBench audit](https://github.com/Infatoshi/kernelbench.com/blob/3b3a329728be0126a10d1e7a5297c0037c7f069d/benchmarks/mega/results/annotations/20261118_150415_agy_gemini-4-neon-xhigh_02_kimi_linear_decode.yaml#L92-L115) identified three places where Neon's Kimi-Linear decode kernel clears a norm too early. We tried giving attention and the mixture of experts separate slots. **syncsan reported four conflicting instruction pairs before the change and none after.**

In the [published kernel](https://github.com/Infatoshi/kernelbench.com/blob/3b3a329728be0126a10d1e7a5297c0037c7f069d/public/data/mega/code/20261118_150415_agy_gemini-4-neon-xhigh_02_kimi_linear_decode.solution.py.txt#L999-L1192), block 0 waits for 64 router blocks before clearing `g_norm_sq`. The shared-expert blocks also read that word, but they never increment the router counter. The grid barrier comes after the reset. With two slots, each phase can clear its own accumulator while other blocks still read the previous one.

## What the grader saw

The upstream audit reported no failures in 60 graded repeats and one bad step under concurrent load. On Dec 13, 2026 we revisited [case 34](ai-kernels.md) on an RTX PRO 6000 Blackwell Server Edition. We ran Mega's `check.py` directly without syncsan. The published kernel failed the attention case at seed 76, context 2048. Output cosine was **0.0130** against a minimum of **0.98**. The same input scored **0.9994** on repeat.

| Source | First check | Repeat | Second GPU allocation |
|---|---|---|---|
| Published | Failed | Passed | 4/4 passed |
| Two slots | Passed | Passed | 4/4 passed |
| Published + delay | Shape/finite failure | Same failure | — |
| Two slots + delay | Passed | Passed | — |

The delay makes shared-expert blocks wait just before reading the norm. It's a separate stress test. All repeats used the same inputs. The two-slot change covers all three resets, and the cause of the single native failure remains open. The upstream audit also discusses near-ties in routing.

On the second allocation, each instrumented check covered 12 launches. All passed, including both current-value controls and both adversarial runs. **Neither adversarial run substituted a load.** syncsan saw reads followed by a zero store from block 0. Returning an older value can't make an earlier reader see a later reset. We excluded six attempts on the first allocation because the preload reached the timeout wrapper and the logs showed no target coverage.

The separate timing harness reported 0.14% and 2.47% lower speedup scores with two slots. Each invocation timed its own PyTorch baseline, with the original kernel first in both comparisons. Two comparisons leave the overhead unresolved. We didn't run the [official regrade](https://github.com/Infatoshi/kernelbench.com/blob/3b3a329728be0126a10d1e7a5297c0037c7f069d/benchmarks/mega/scripts/regrade_sequential.sh#L299-L314).

## Verify offline

From the repo root, run `python3 -I reproduce/neon/verify.py`. It checks the [archive](../../reproduce/neon/evidence.json) checksum, grader results, coverage, and score arithmetic using only the standard library. Identical grader lines are stored once and referenced by `grader`. This checks the recorded observations without downloading or running the submission.

For a byte-level check, point `KB` at a local [KernelBench tree](https://github.com/Infatoshi/kernelbench.com/tree/3b3a329728be0126a10d1e7a5297c0037c7f069d) at `3b3a329728be0126a10d1e7a5297c0037c7f069d`. This optional step checks all six grader files and the four solution hashes, then writes the variants for inspection.

```bash
work=$(mktemp -d)
python3 -I reproduce/neon/verify.py --prepare "$KB" "$work/arms"
diff -u "$work/arms/original/solution.py" "$work/arms/repair/solution.py"
```

<details>
<summary>Optional GPU rerun (executes third-party Python and CUDA)</summary>

Review the inputs first. Use a disposable x86-64 Linux GPU sandbox with no credentials, sensitive mounts or network access at run time. Hashes identify the files; they don't make them safe. The [runner](../../reproduce/neon/gpu.sh) uses a local GPU. Prepare the environment before disconnecting: CUDA 13.0.3 devel on Ubuntu 24.04, Python 3.12, a C++ toolchain, CMake, curl, bzip2 and GNU timeout.

```bash
python3 -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python3 -m pip install syncsan==0.11.2 ninja numpy pyyaml setuptools wheel
syncsan build --arch 120
```

Inside the isolated environment, set `KB` to the pinned tree. Run each schedule on a fresh RTX PRO 6000 allocation. The first skips the six invalid attempts. The second alternates the native run order before checking both kernels with syncsan.

```bash
bash reproduce/neon/gpu.sh --run-untrusted "$KB" first
bash reproduce/neon/gpu.sh --run-untrusted "$KB" second
```

Each invocation prints its local log directory and continues after numerical failures. Keep logs private. Compare `FAIL`/`PASS`, launch and pair counts, and `loads returned` with the archive. Scheduling can vary; the native failure may never recur.

</details>
