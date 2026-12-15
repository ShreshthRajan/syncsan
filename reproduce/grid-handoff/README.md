# Which side of a GPU barrier needs the fence?

Two blocks write to global memory, wait for each other, then read each other’s data. Both versions of this [CUDA example](probe.cu) got all 16,384 answers right on a Tesla T4. [syncsan](../../README.md) reported two conflicts on every run of the first version. Adding one fence removed both.

The example follows [a grid barrier Yang Xu fixed in FlashInfer](https://github.com/flashinfer-ai/flashinfer/pull/7654). The FlashInfer regression checks the generated PTX and exercises the production barrier. This is a small CUDA version of the same handoff, so you can try it without building FlashInfer.

## Try it

[Open the example in Colab](https://colab.research.google.com/github/ShreshthRajan/syncsan/blob/f75f7f40deb803500efae6596aa99157e529816f/reproduce/grid-handoff/barrier.ipynb) and choose **Runtime → Run all**. The notebook tries the numerical check first, then checks the order of the accesses.

To run locally on x86-64 Linux with an NVIDIA GPU that supports cooperative launches, Python 3.9+ and `nvcc`, run these commands from this directory. The demo builds the detector for your GPU. The commands below target a T4. Use `sm_90` for an H100.

```bash
python -m pip install syncsan==0.11.3
syncsan demo
nvcc -arch=sm_75 -lineinfo probe.cu -o original
nvcc -arch=sm_75 -lineinfo -DPUBLISH probe.cu -o fixed
syncsan run --kernel publish_probe -- ./original
syncsan run --kernel publish_probe -- ./fixed
```

Look for `words=16384 mismatches=0 count=0 sense=128` and one instrumented launch in each run. The two reports on the original point to the [store on line 37 and load on line 39](probe.cu#L37-L39), in opposite orders.

## Why two reports?

The first barrier protects the read. The second protects the same memory from being overwritten in the next round. Both call the same function.

The last block already executes a [fence after it counts the arrivals](probe.cu#L23). That fence cannot publish another block’s earlier writes. Each block needs to order its own accesses **before** it announces its arrival. `-DPUBLISH` adds [that fence](probe.cu#L16) between `__syncthreads()` and the atomic increment. See the [upstream change](https://github.com/flashinfer-ai/flashinfer/blob/33ac39b0eeb5c13d7771808c5028dae965eb2a40/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_w4a16_kernel.py#L4643-L4667).

## What we measured

On a Colab T4 with CUDA 13.0.88 and driver 580.82.07, we ran each version once natively, once under each setting of `SYNCSAN_WARP_ORDER` and three more times at the default setting in reverse variant order. All five instrumented runs per version gave the same result: two pairs before the fence, zero after. We saw no numerical failure.

`compute-sanitizer --tool racecheck` (2025.3.1.0) reported zero hazards on both versions. That’s expected: [NVIDIA’s racecheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#racecheck-tool) checks shared memory. The two blocks here exchange data through global memory.
