# Data races in AI-written GPU kernels that pass their tests

A [KernelBench Mega submission](neon.md) failed its own correctness check on an RTX PRO 6000, then passed
on the same inputs. Both runs were uninstrumented. One block could clear a buffer while other blocks were still reading it. The benchmark authors
had spotted the early reset in their audit. We tried a second buffer. The four conflicting instruction pairs
that [syncsan](../../README.md) reported on the original disappeared.

[Open the notebook](https://colab.research.google.com/github/ShreshthRajan/syncsan/blob/58458fc3d792c7d4403b4bf7a20ff7fa1402fa8e/examples/colab.ipynb)
to see the recorded failure and the reports before and after the fix. You can read both on a CPU. With an NVIDIA
GPU, the notebook also runs a small CUDA kernel that gets the right answer with and without a necessary fence.

## Result

On December 4, 2026, we reviewed 31 kernels against the PTX memory model. **We found races in 13 of 29
KernelBench Mega submissions and 1 of 2 KernelBench-Hard submissions.** Ten had ordering errors between blocks.
The other four reused shared memory within a block before all readers had finished. We selected these kernels
for cross-block communication, so the counts don't estimate the race rate in generated kernels generally.

All 31 passed their ordinary checks in this study (1 to 4 runs each). Seven failed in adversarial mode and
passed the control, which redirects loads but returns current values. The source review determines the verdict.
The numerical comparison tests sensitivity to stale reads.

We checked [selected handoffs](../../reproduce/ai_kernels/litmus/) as small PTX programs with Dartagnan.
Those checks cover the reduced protocols. They don't establish that PTX permits each numerical output of a full
kernel. Case 34 has no corresponding litmus test.

## Where the kernels come from

We counted kernels that pass their tests and synchronize blocks through global memory, reading each one.

| Source | Test-passing kernels | With cross-block sync |
|---|---|---|
| Sakana AI CUDA Engineer archive | 16,459 | 0 |
| KernelBench samples | about 13,000 | 0 |
| CUDA-L1 | 1,250 | 0 |
| flashinfer-trace agent solutions | 393 | 0 |
| [kernelbench.com](https://github.com/Infatoshi/kernelbench.com) Mega (Kimi-Linear decode megakernels) | 69 | 31 |
| KernelBench-Hard | 49 | 3 |

The older collections have none: their kernels are single-block-at-a-time operators. All of these come from 2026
frontier-model megakernel work. Of the 34, one had its cooperative path switched off, one failed its check natively on
our setup, and one timed out under syncsan, which leaves 31.

## The bugs

| Shape | Kernels | What is missing |
|---|---|---|
| Grid barrier polls a volatile counter, no fence after the spin | 4, 11, 27 | acquire |
| Grid barrier arrival is a relaxed `atomicAdd` with no fence before it | 5, 7 | release |
| Last block reads the other blocks' partials, but its only fence comes before its ticket (CUDA's threadFenceReduction shape) | 13, 15, 27 | acquire |
| Last arriver bumps the generation or sets the flag right after its relaxed ticket | 13, 19 | acquire |
| Fences in every thread, then a barrier, then a relaxed arrival by thread 0 | 6 | release (racy under PTX, probably harmless on current GPUs) |
| A block zeroes a buffer other blocks may still be reading | 34 | ordering between the phases |
| Shared-memory buffer rewritten with no barrier after it was read | 12, 17, 19, 21, 26 | `__syncthreads()` |

A fence after a successful poll can supply a missing acquire. Case 34 needs a different fix: a block must wait
for all readers before it clears the buffer, or use a separate buffer for the next phase. The benchmark's
[November 19 audit](https://github.com/Infatoshi/kernelbench.com/blob/3b3a329728be0126a10d1e7a5297c0037c7f069d/benchmarks/mega/results/annotations/20261118_150415_agy_gemini-4-neon-xhigh_02_kimi_linear_decode.yaml#L92-L115)
already identified the early resets.

## Per kernel

H100 and B200 kernels ran with the benchmark's graded random seeds only, because its newer attention cases stop with a
grader error on H100 before any solution runs. Kernels graded on an RTX PRO 6000 ran on one.

| # | Model | Normal run | Adversarial / control | Verdict |
|---|---|---|---|---|
| 4 | GLM 5.2 | pass | fail (0.338) / pass | race: no acquire after the spin |
| 5 | GLM 5.3 | pass | fail (non-finite) / pass | race: no release before the arrival |
| 6 | Claude Fable 5.1 | pass | fail (0.94-0.97) / pass | race under PTX only |
| 7 | Muse Spark 1.3 | pass | fail (0.009-0.018) / pass | race: no release before the arrival |
| 11 | Claude Fable 5.2 | pass | fail (0.14-0.21) / pass | race: no acquire after the spin |
| 13 | Ergo 1.0 | pass | fail (0.85-0.89) / pass | race: generation bump and last-block reads |
| 15 | Claude Fable 5 (paged attention) | pass | fail / pass | race: last block reads without an acquire |
| 19 | Kinetic-0715 | pass | pass | race: flag set without a fence; shared-memory race |
| 27 | DeepSeek Flash | pass | pass | race: no acquire after the spin |
| 34 | Gemini 4 Neon | pass | fails under instrumentation alone | race: buffer zeroed while still read |
| 12, 17, 21, 26 | Gemini 4 Carbon, GPT-5.6 Sol (2), GPT-6 Astra Pro | pass | nothing to substitute | shared-memory race inside a block |
| 17 others | Claude Fable 5, 5.1, Opus 5.5, Sonnet 5.5, GPT-6 Sol, 6.1 Sol, 6.2 Astra (2), Gemini 3.8 Flash (2), Grok 4.5, 4.7, Muse Spark 1.3, Kinetic 1m, ... | pass | | no race found |

For case 4 we have a failure only from the default mode, with lost release records. The other six failures held with
`SYNCSAN_WARP_ORDER=0`. Cases 5 and 15 also produced warnings about substitutions across accesses of different
widths. Case 34 failed under instrumentation before syncsan substituted any values, so it isn't one of the seven.

## What syncsan got wrong

In two kernels the default warp-order mode reported conflicts across correct handoffs. All 49 pairs in one
kernel and all five across `grid.sync()` in the other disappeared with `SYNCSAN_WARP_ORDER=0`. In the first
kernel even the output was wrong under adversarial mode with the default settings. Counting failures alone would
have added a false positive.

We also excluded reports about a counter reset after an `acq_rel` ticket and about accesses across release/acquire
barriers where we couldn't establish a source-level race.

## Reproducing

syncsan 0.11.1 from PyPI, built for the GPU each kernel was graded on, run through Modal:
[reproduce/ai_kernels](../../reproduce/ai_kernels/). The kernels and their checks are MIT-licensed, from
[Infatoshi/kernelbench.com](https://github.com/Infatoshi/kernelbench.com). The source lines behind each verdict are
in [VERDICTS.md](../../reproduce/ai_kernels/VERDICTS.md).
