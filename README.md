# syncsan

syncsan is a race detector for CUDA. I wrote it to debug megakernels, where one block often writes a result to
memory and increments a counter to let another block know it's ready. Without the right fences, the second block
can see the new counter and still read the old data. syncsan points you to both accesses, even on a run that
gives the right answer.

## Quick start

On x86-64 Linux with an NVIDIA GPU, Python 3.9+ and `nvcc`, try:

```bash
pip install -U syncsan
syncsan demo
```

The demo builds syncsan for your GPU and runs the same kernel with and without a fence. Both runs should
print the correct sum. Only the first should report a race. [Open the Colab notebook](https://colab.research.google.com/github/ShreshthRajan/syncsan/blob/main/examples/colab.ipynb)
to inspect the recorded runs on a CPU or try the demo on a GPU.

To check your own program, put `syncsan run --` before your usual command:

```bash
syncsan run -- python generate.py
```

syncsan instruments compiled kernels with [NVBit](https://github.com/NVlabs/NVBit). Compile with `-lineinfo`
to get source lines in the report. To skip the demo, build once with `syncsan build --arch 90` for an H100
(`75` for T4, `80` for A100, `100` for B200).

## A missing fence

In [handoff.cu](examples/handoff.cu), one block writes the numbers 1 through 256. The other waits for the
counter to change, then adds them up. Here's what happened on an [H100](results/example/h100_20261124/example.log):

![The sum is correct, but syncsan flags lines 15 and 26. With stale reads the sum drops from 32896 to 0.](docs/demo.svg)

Why flag a correct sum? The reader calls `__syncthreads()` after the wait, but that only synchronizes threads
in its own block. To see the other block's writes, the thread watching the counter needs a
[fence after the wait](examples/handoff.cu#L22).

In the last run, `SYNCSAN_ADVERSARIAL=1` makes syncsan substitute older values at the reported loads.
The reader gets the zeros left over from initialization. Add the fence and the report disappears. Even in
adversarial mode the sum is back to 32896.

What if only the last block to arrive runs a fence? Try [a two-block version of a barrier FlashInfer fixed](reproduce/grid-handoff/).
Both versions got all 16,384 answers right on a T4. [Run the experiment in Colab](https://colab.research.google.com/github/ShreshthRajan/syncsan/blob/main/reproduce/grid-handoff/barrier.ipynb)
to see why each block needs a fence before it signals.

## Bugs in real kernels

[SuperLU_DIST](docs/findings/superlu.md) had the other half of this bug. The developers had just put a fence
back after the wait in their GPU solver. syncsan still flagged the code. The block writing the partial sum
needed a fence of its own **before** it signaled the reader. The [maintainers added it](https://github.com/xiaoyeli/superlu_dist/issues/261),
and the relative error in the same adversarial test fell from `0.74` to `6.2e-15`.

[Tanish Gudise](https://github.com/HazyResearch/Megakernels/issues/15) traced a race in Hazy Research's
[Llama-1B megakernel](docs/findings/hazy-megakernel.md) to a buffer called `silu_out`. We filled it with NaNs
before each decode step and ran without syncsan. The kernel should overwrite every NaN before reading it.
Instead, NaNs reached the logits in all 1,000 generations. With release/acquire counters, none did.

We also [reviewed 31 kernels written by language models](docs/findings/ai-kernels.md) that passed their tests
and used cross-block synchronization. We found races in 14. Seven failed the benchmark's own check when syncsan
supplied stale values and passed when it supplied current values.

One of the [KernelBench Mega submissions](docs/findings/neon.md) cleared a buffer while other blocks could
still be reading it. The benchmark authors had spotted the early reset in their audit. We tried two buffers
instead of one. The four reports disappeared. You can [check the recorded results](docs/findings/neon.md#verify-offline)
without a GPU.

Would you have found these by running the kernel again? We took 35 bugs that other projects had already fixed, one per
codebase, and gave each method the same time on a T4. syncsan found 27. Adding random delays found 18, running
again found 15, and NVIDIA's compute-sanitizer found 8. The [results for every bug](results/comparison/) include the ones it missed.

The [other write-ups](docs/findings/) cover [Lucebox's grid barrier](https://github.com/Luce-Org/lucebox/pull/1136)
and how we reproduced a [race between a warp and the copy engine in DeepGEMM](docs/findings/deepgemm.md).

## Checking your own kernel

Checking every kernel in a model can be slow. To check just the kernels with `attention` in their names, run:

```bash
syncsan run --kernel attention -- python generate.py
```

If you try adversarial mode, run `SYNCSAN_ADVERSARIAL=control` too. It redirects loads the same way but returns
current values. If only the stale values break your test, check the reported accesses in the source. The test
alone can't tell you whether the PTX memory model permits that exact output.

Within a kernel launch, syncsan checks global memory across blocks and shared memory across warps. It doesn't
check races between lanes of the same warp. The [implementation notes](docs/how-it-works.md) explain how
syncsan reconstructs synchronization from GPU instructions. We [compare it with a PTX model checker](validation/)
on 81 small programs and 6,000 generated ones. syncsan reported none of the 3,986 generated programs that the model checker
found race-free, and all 1,888 with a race. The comparison runs syncsan's GPU code on a CPU, so you can repeat it without a GPU:

```bash
python3 tests/replay/check.py suite
python3 tests/replay/check.py generated
```

We tested version 0.12.1 on a T4. The bug comparison ran with 0.12.0, and the H100 results linked here are from 0.11.3 and earlier.

To fail a [CI job](examples/github-actions.yml) on a report, add `--exitcode 1` before `--`.
[MegaBake](https://github.com/megabake/megabake/pull/30) includes an opt-in script for checking its SM90 megakernel tests.

## License

syncsan is licensed under [Apache 2.0](LICENSE). To cite it, see [CITATION.cff](CITATION.cff).
