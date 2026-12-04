# AI-written kernels with cross-block synchronization

Scripts behind [docs/findings/ai-kernels.md](../../docs/findings/ai-kernels.md).

- `scan.py`, `cases.tsv`, `kernels.tsv`, `pick_kernel.py`: the census and the 34 cases (file name, synchronizing
  kernel, GPU it was graded on).
- `modal/modal_aik.py`: runs each case's own `check.py` natively, under syncsan 0.11.1, and in adversarial and control
  mode, on Modal (`SYNCSAN_GPU=RTX-PRO-6000|H100|B200 modal run reproduce/ai_kernels/modal/modal_aik.py --cases 1,5`).
- `litmus/`: one litmus test per synchronization shape found, and Dartagnan's verdicts (`litmus/dartagnan/verdicts.tsv`,
  run by `modal/modal_dartagnan.py`).

The kernels and their check harnesses are not copied here. Get them from
[Infatoshi/kernelbench.com](https://github.com/Infatoshi/kernelbench.com) (MIT): put the Mega problem and solutions under
`kbmega/problem` and `kbmega/solutions`, and the KernelBench-Hard ones under `kbhard/`, as `cases.tsv` names them.
