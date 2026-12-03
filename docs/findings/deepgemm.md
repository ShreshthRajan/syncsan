# DeepGEMM's tensor-map race (PR #343)

DeepGEMM's SM90 k-grouped contiguous FP8 GEMM, the weight-gradient kernel, rewrites its A and B tensor maps in global
memory when the scheduler moves to the next group. TMA loads issued for the previous group may still be reading those
maps, so the output changes from run to run. Ivan Komarov found and fixed it in
[deepseek-ai/DeepGEMM#343](https://github.com/deepseek-ai/DeepGEMM/pull/343): `cp.async.bulk.commit_group` and
`cp.async.bulk.wait_group.read 0` before the rewrite, plus a `__syncwarp` that keeps `ptxas` from moving the stores
above the wait.

This is a known bug that was already fixed. Ivan suggested it as a test. syncsan 0.11.0 missed it, and 0.11.1 finds
it.

## The race

The TMA unit reads the 128-byte tensor map when it executes a `cp.async.bulk.tensor` load. That read is part of the
load and is not finished when the instruction issues. It is finished once the issuing thread's
`cp.async.bulk.wait_group.read` returns, or once the load's mbarrier completes. One thread of the TMA warp rewrites the
map with four 16-byte stores (`STG.E.128`). Without a wait in between, those stores race with the TMA unit's read.

## Results

H100, CUDA 12.8, DeepGEMM built at 54e2261 (before the fix), with the fixed kernel taken from a6a9339. The shape the PR
adds (8 groups, m=768, n=2048, groups of 128 or 256 along k) runs on fixed inputs.

| Kernel | Native, 100 runs | syncsan 0.11.0 | syncsan 0.11.1 |
|---|---|---|---|
| 54e2261 (before the fix) | 64 or more distinct outputs, worst error 0.00162 (the test asserts < 0.001) | 0 races on the maps, 19 false reports in shared memory | 32 races, every one a TMA load (`UTMALDG`) against a store to a map |
| a6a9339 (the fix) | 1 distinct output, error 0.000105 | 19 false reports in shared memory | 0 |

The upstream test passes on both commits, because it runs the shape once. An earlier run of 300 repeats gave the same
picture, with a worst error of 0.00176 to 0.00205.

## What changed in syncsan

- **Tensor-map reads.** A TMA instruction whose tensor map lives in global memory now also reads the map's 128 bytes
  through the block's copy engine. The read is ordered before later accesses once the block waits: `wait_group.read`, or
  the copy's mbarrier. `SYNCSAN_TMAP=0` turns this off.
- **A false positive on CUTLASS's mbarrier wait.** `ClusterBarrier::wait` compiles to a `TRYWAIT` and then a slow path,
  `@!P0 NANOSLEEP.SYNCS` and `@!P0 SYNCS.PHASECHK.TRANS64 P0`. syncsan read the guard predicate as the result, so a wait
  that finished on the slow path ordered nothing. In DeepGEMM this produced the 19 shared-memory reports, between the TMA
  writes of the scale factors and the math warps' reads after their wait on the same barrier.

Each change has known-answer cases in [tests/race_cases.cu](../../tests/race_cases.cu): `tma_map_rewrite_racy`,
`_waitread`, `_mbar`, `tma_load_hint_waited` and `_otherbar`.

Adversarial mode doesn't apply here: it changes what a warp's own loads return, and the reader in this race is the TMA
unit. [reproduce/daytona/deepgemm.sh](../../reproduce/daytona/deepgemm.sh) reruns the table.
