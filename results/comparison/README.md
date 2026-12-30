# 35 real bugs, four ways to look for them

Each bug is a pull request or commit that fixed a missing barrier, fence or ordering in CUDA code. Every method got the same time on each
version of a kernel, 60 seconds or 20 times the native run, whichever is longer. A bug counts as found when the method flags the
old version within that time and stays quiet on the fixed one.

| Method | Found, of 35 | Only syncsan found | Only this found | p |
|---|---|---|---|---|
| syncsan (frozen before the runs) | 27 | | | |
| Random delays at memory instructions | 18 | 10 | 1 | 0.012 |
| Running it again | 15 | 16 | 4 | 0.012 |
| compute-sanitizer (racecheck and synccheck) | 8 | 19 | 0 | < 0.001 |

p is a two-sided exact McNemar test, not corrected for having looked at the counts as they came in. The runs were on a Tesla T4 from
Colab's free tier, December 23 to 28, 2026.

## Every bug

Seconds until the method flagged the old version. A dash means it didn't. The last column is the version released as 0.12.0.

| Fix | syncsan, frozen | Delays | Rerunning | compute-sanitizer | 0.12.0 |
|---|---|---|---|---|---|
| [AbeCoull/prism-q #671](https://github.com/AbeCoull/prism-q/pull/671) | - | - | 0.4 | - | 7.0 |
| [accel-sim/gpu-app-collection #91](https://github.com/accel-sim/gpu-app-collection/pull/91) | 0.9 | - | - | 2.6 | 3.7 |
| [bitsandbytes-foundation/bitsandbytes #1061](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1061) | 13.9 | 12.9 | 0.8 | - | not run |
| [BrainyBlaze/xlog #657](https://github.com/BrainyBlaze/xlog/pull/657) | 2.2 | 4.6 | - | - | 4.0 |
| [Brontir/NInferno #881](https://github.com/Brontir/NInferno/pull/881) | - | - | - | - | - |
| [cjolivier01/hm-cupano #29](https://github.com/cjolivier01/hm-cupano/pull/29) | 13.3 | - | 0.6 | - | 16.6 |
| [Flo5k5/ninfer-v100-sm70 #52](https://github.com/Flo5k5/ninfer-v100-sm70/pull/52) | 7.1 | 7.4 | - | - | 4.2 |
| [gnss-sdr/gnss-sdr #1120](https://github.com/gnss-sdr/gnss-sdr/pull/1120) | 1.2 | - | 0.3 | - | 1.4 |
| [ikawrakow/ik_llama.cpp #1649](https://github.com/ikawrakow/ik_llama.cpp/pull/1649) | 34.9 | 34.2 | 4.3 | - | 17.3 |
| [ikawrakow/ik_llama.cpp #2780](https://github.com/ikawrakow/ik_llama.cpp/pull/2780) | 2.8 | - | - | - | 3.2 |
| [jgeorger/playground #2](https://github.com/jgeorger/playground/pull/2) | - | - | 0.3 | - | - |
| [JustVugg/colibri #1098](https://github.com/JustVugg/colibri/pull/1098) | 35.8 | - | 3.5 | - | 25.1 |
| [karpathy/llm.c #522](https://github.com/karpathy/llm.c/pull/522) | - | 44.3 | - | - | 10.5 |
| [kekzl/imp #1750](https://github.com/kekzl/imp/pull/1750) | 30.3 | 30.9 | 1.8 | - | 15.1 |
| [Kmic-68/llama.cpp #4](https://github.com/Kmic-68/llama.cpp/pull/4) | 4.9 | 5.7 | - | 24.0 | 6.4 |
| [kuraneko1/IKISUGI #29](https://github.com/kuraneko1/IKISUGI/pull/29) | 4.6 | 17.4 | - | - | 8.8 |
| [lvyufeng/PocketLLM #684](https://github.com/lvyufeng/PocketLLM/pull/684) | 5.1 | - | 0.6 | 15.4 | 5.7 |
| [nntile/nntile #463](https://github.com/nntile/nntile/pull/463) | 6.1 | 15.3 | - | 14.0 | 1.9 |
| [nvidia-isaac/cuNLS #43](https://github.com/nvidia-isaac/cuNLS/pull/43) | 1.9 | 1.9 | 0.4 | - | 2.1 |
| [NVIDIA/cccl #4556](https://github.com/NVIDIA/cccl/pull/4556) | 1.0 | - | - | - | 1.1 |
| [NVIDIA/cuopt #2381](https://github.com/NVIDIA/cuopt/pull/2381) | 3.6 † | - | - | - | 5.6 |
| [NVIDIA/cuvs #1846](https://github.com/NVIDIA/cuvs/pull/1846) | 4.4 | 4.9 | 16.5 | - | 2.5 |
| [NVIDIA/Fuser #5252](https://github.com/NVIDIA/Fuser/pull/5252) | - | - | 0.7 | - | - |
| [ORNL/HeCBench #500](https://github.com/ORNL/HeCBench/pull/500) | 1.1 | 1.1 | 0.3 | 2.7 | 1.6 |
| [pyscf/gpu4pyscf #986](https://github.com/pyscf/gpu4pyscf/pull/986) | 1.1 | 1.1 | - | 13.0 | 1.1 |
| [santarinto/qwen4-fast-sm75 #13](https://github.com/santarinto/qwen4-fast-sm75/pull/13) | 28.0 | 22.5 | - | - | 7.2 |
| [SceneWorks/inference #1259](https://github.com/SceneWorks/inference/pull/1259) | 21.0 | - | 2.8 | - | 11.0 |
| [scverse/rapids-singlecell #668](https://github.com/scverse/rapids-singlecell/pull/668) | 6.1 | 6.4 | - | - | 16.3 |
| [sfumato-ai/tela #170](https://github.com/sfumato-ai/tela/pull/170) | 20.6 | - | - | - | 3.8 |
| [sgl-project/sglang #50787](https://github.com/sgl-project/sglang/pull/50787) | 1.4 | 6.8 | - | 2.9 | 1.5 |
| [superposition/qualia #208](https://github.com/superposition/qualia/pull/208) | 1.6 | 1.9 | - | - | 5.5 |
| [supranational/sppark 9e5c795](https://github.com/supranational/sppark/commit/9e5c7951d4ff4992f78af26f48d3c9230b8c4136) | 4.7 | 4.9 | - | 56.7 | 4.1 |
| [ThinkersJournal/baracuda #257](https://github.com/ThinkersJournal/baracuda/pull/257) | 21.2 | - | - | - | 9.7 |
| [velox-foundation/velox #17893](https://github.com/velox-foundation/velox/pull/17893) | - | - | - | - | 7.0 |
| [webhead2oo9/mistral5 #2](https://github.com/webhead2oo9/mistral5/pull/2) | - | - | 0.6 | - | 33.7 |

† Also reported the fixed version, so it isn't counted as found. 0.12.0 no longer does.

## What to know before quoting this

- **How the bugs were picked.** A script froze 17,763 pull requests before anyone read them. AI agents screened the ones that change
  synchronization in an existing CUDA file. The list, the time limits and the scoring were fixed before the first run. The list takes one
  bug from each of 40 codebases. Three need a newer GPU or more shared memory than a T4 has, and two stop with an error there on their own.
  That leaves 35.
- **Most are missing barriers inside one block.** Only a few need ordering between blocks.
- **Two runs were redone after we saw the results.** Our runner had named the kernels in imp #1750 and tela #170 in a form syncsan
  didn't match, so nothing was checked. syncsan found both when run properly. Counted as misses, they give 15 to 5 against rerunning
  (p = 0.041) and 9 to 2 against delays (p = 0.065).
- **What the frozen version missed.** Five runs didn't finish in time: Fuser, NInferno, playground, mistral5 and velox. llm.c needs 2-byte accesses, which
  that version skipped, and prism-q ran out of room to track releases.
- **0.12.0 is not a held-out result.** It found 31 of the 34 bugs we reran, against 26 for the frozen version on the same 34. Some of its
  fixes came from these bugs. Its three misses all ran out of time. On fixed versions its only report was in sppark, on a second pair of
  accesses that the fix doesn't touch and that a PTX model checker also calls a race.
