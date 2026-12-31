# Changelog

## 0.12.1 (2027-01-01)

**If you used 0.12.0, please upgrade.** It reports some correct code. Say one warp hands data to another block, which hands it on to a second
warp of the first block. 0.12.0 treats the two warps as unordered and reports a race in every run. Among 2,953 correct
programs built around such handoffs it reported 314.

Correct code that 0.12.0 reported:

- The handoff above, in launches of any size.
- A thread that reads a flag with `.gpu` scope and then again with `.cta` scope.
- A release followed by a relaxed store to the same flag by the same warp.

Races that 0.12.0 missed:

- A fence placed before an acquire doesn't pass on what the acquire brought. syncsan now notices.
- When a third block releases a lock without acquiring it, the next owner is no longer ordered after the first.
- A write between a fence and the flag store that follows is no longer covered by the release, even two blocks further on.

Source lines are now looked up only for the kernels in a report. On a module with 32 large kernels, a run went from about 100 seconds to 13.

**Tested on a T4:** the known-answer cases (49 of 49, 23 need a newer GPU), the buggy and fixed versions of cuOpt and prism-q, and the llm.c and Fuser bugs. On a CPU, 5,029 correct programs that
played no part in the fixes: none reported, in launches of up to 320 blocks and above. The 35-bug comparison ran with 0.12.0 and hasn't been repeated. The
build for the H100 still hasn't run on one.

## 0.12.0 (2026-12-30)

Fewer false reports and fewer missed races. Rebuild after upgrading with `syncsan demo` or `syncsan build --arch 90` (use your GPU's
architecture).

Races it used to miss:

- Accesses of 1 and 2 bytes are checked. Half-precision data was skipped before, which hid [llm.c #522](https://github.com/karpathy/llm.c/pull/522).
  Two accesses race only if they share a byte.
- When a second read replaces an earlier one that a later write also races with, syncsan remembers both.
- An atomic or strong read excuses a later plain access only from the write that read saw, not from any strong write to the word.
- A warp's accesses between its fence and its flag store, or after a release, no longer count as released.

Correct code it used to report:

- An acquire could miss the release its load had read when the warp waited a long time between syncsan's check and the load. syncsan now counts
  releases before and after the load, where it used to compare times. `SYNCSAN_ACQ_SLACK_US=0` still turns this off.
- An acquire could copy a clock while another block was updating it.
- With two warps of a block releasing through one counter, the last release didn't cover the first.
- In launches of more than 320 blocks, a flag between two warps of one block wasn't seen as ordering them.
- A block that uses more than 64 flags runs out of room to track them. syncsan now leaves out the pairs it can't judge and prints how many.

New: `tests/replay/` compiles the GPU callbacks for the CPU and replays 4,081 small programs against a PTX model checker's verdicts.
`syncsan run --kernel` also accepts a kernel's mangled name.

**Tested on a T4:** [35 bugs from real projects](results/comparison/), 34 of them with this version. The known-answer cases last ran
on a T4 with a build from December 25 (49 of 49), before the byte checks were added. This version builds for the H100 but hasn't run on one.
The last H100 results are for 0.11.3.

## 0.11.3 (2026-12-15)

Run `syncsan demo` to try a missing fence and its fix without cloning this repo. After upgrading, rebuild
with the demo or `syncsan build --arch 90` (use your GPU's architecture). Each version now has its own build
cache, so an upgrade can't silently keep using an old `syncsan.so`.

Some memory checks computed the address of `[R40.X8]` as `R40`. syncsan now applies the X4, X8 and X16
multipliers to the register before adding the offset. On an L4, a PyTorch `cumsum` test went from 156 reported
pairs to zero over six launches. Both builds skipped one write instruction.

The [validation table](validation/AGREEMENT.md) previously counted four failed H100 processes as clean.
We replaced that snapshot with the original 0.11.0 release run and added a separate H100 run of this detector.
Both agree with the PTX checker on 78 of 81 tests. The runners now reject crashes, missing results and empty
instrumentation. The [Neon case study](docs/findings/neon.md) includes a CPU-only check of the archived results.

## 0.11.2 (2026-12-07)

- `SYNCSAN_GATE=<file>` checks only kernel launches made while that file exists, so a test harness can leave its setup,
  input generation and reference kernels unchecked and check just the code under test.
- `SYNCSAN_CHECK_NC=strict` reports an `ld.global.nc` load of a word that another warp wrote earlier in the same launch.
  The PTX memory model does not cover the non-coherent path, so no release or acquire makes that read safe. The default
  is unchanged: nc loads are skipped.
- Known-answer tests: seven new cases, 70 in all, all passing on an H100.

## 0.11.1 (2026-12-02)

- Fixed missed races: a TMA instruction's read of its tensor map in global memory was not checked. It is now a
  copy-engine read of the map's 128 bytes, finished at the issuing thread's `cp.async.bulk.wait_group.read` or the
  copy's mbarrier, so a store that rewrites the map before then is reported (`SYNCSAN_TMAP=0` turns it off). Found
  on DeepGEMM's k-grouped GEMM before the fix in PR #343: 32 races before the fix, 0 after it.
- Fixed false reports: CUTLASS's `ClusterBarrier::wait` finishes on a predicated slow path (`@!P0 SYNCS.PHASECHK.TRANS64
  P0`), whose guard syncsan read as its result, so a wait that finished there ordered nothing. This caused 19 false
  shared-memory reports in DeepGEMM.
- Known-answer tests: five new cases, 63 in all, all passing on an H100.

## 0.11.0 (2026-12-01)

Checked against the PTX memory model: `validation/` generates 81 litmus tests twice, for Dartagnan (PTX 6.0 and 7.5)
and as CUDA kernels for syncsan. On an H100, 0.11 agrees with Dartagnan on 78 of 81 (0.10.6: 52 of 67 on a T4); the
three left are what a binary can't show (`validation/CHANGES_0.11.md`).

- Fixed false reports: synchronization between the warps of one block through a flag (`st.release.cta` /
  `ld.acquire.cta`, or a CTA fence with a relaxed or volatile flag, in shared or global memory), which 0.10 modeled only
  through barriers and mbarriers. Ginkgo's sync-free LU no longer reports, and its adversarial run stays correct.
- Fixed false reports: a shared-memory atomic the compiler splits into a load and a CAS loop (64-bit add, float add,
  max) had its load checked as a plain read (WarpCore's `size()`).
- Fixed false reports: `st.release.sys`, `fence.acq_rel.sys` and `fence.sc.sys` made no release, because the call
  placed right after `MEMBAR.*.SYS` never ran. It now runs after the MEMBAR's `ERRBAR`.
- Fixed missed races: `.cta`-scoped strong accesses (`.STRONG.CTA`, `.STRONG.SM` on sm_90) synchronized with other
  blocks; they are now morally strong, a release or an acquire only within their block.
- Fixed missed races and false reports: an acquire joined whatever its location held when the fence ran, including a
  release that landed after the load. It now joins the release its load could have read: a release more than
  `SYNCSAN_ACQ_SLACK_US` (default 20) after the load is left out.
- `docs/how-it-works.md` states the release, RMW-chain, acquire and `fence.sc` rules as the PTX ISA does (review by
  Haining Tong), with the limits updated for 0.11.

## 0.10.6 (2026-11-29)

- Fixed a false report: a plain store or load to a word that the same thread had just read with an atomic or a strong
  load was reported against the strong writes that read observed. PTX orders it after them (causality order through
  observation, ISA 8.9.5), so it is not a race. This was the "counter reset" in Lucebox's `AtomicGridSync`: the last
  arriver's plain `*counter = 0` after its own `atomicAdd` returned `nblocks - 1`. The 0.7.0 entry below and issue
  Luce-Org/lucebox#1075 listed that reset as a race; it is not, and the only race in that barrier is the missing
  acquire after the generation spin. Known-answer cases `grid_reset_plain` (clean) and `grid_reset_noacquire` (racy);
  Dartagnan litmus tests for the reset in `litmus/` (see its README). The rule can hide a race with an atomic that lands after the
  thread's own one in coherence order.

## 0.10.5 (2026-11-25)

- Runs on compute capability 7.5 (T4, Colab's free GPU): `examples/colab.ipynb`. The known-answer tests skip the cases
  that need sm_80 or sm_90 instructions; three kernels that broke the build below sm_90 are now guarded.
- NVBit's startup banner and context-init warning are off by default.

## 0.10.4 (2026-11-24)

- On PyPI: `pip install syncsan`, which also installs CMake 3.29 or newer.

- Repository reorganized: tool sources in `src/`, findings in `docs/findings/`, runners in `reproduce/` (one table,
  Modal scripts in `reproduce/modal/`), result summaries grouped by project in `results/`, and the cuHadron category
  in `tests/cuhadron/`. The README is rewritten in plain language. No change to the tool.

## 0.10.3 (2026-11-24)

- Fixed a missed race: a release published the block clock at the releasing store instead of at its fence, so accesses
  between the fence and the store counted as released (a spinlock whose only fence follows the lock). The block clock
  now ticks at each fence and the release publishes the fence-time value; an SC fence publishes before the tick.
  `spinlock_no_release` / `spinlock_released` cases; 51 known-answer checks on H100. SuperLU_DIST unchanged (4 pairs on
  587f38f, 0 on 239280c). Found by the puzzles built on syncsan.

## 0.10.2 (2026-11-24)

- SuperLU_DIST: the developers confirmed the incomplete fix syncsan found and fixed it in 239280c; syncsan reports 0
  pairs there and the adversarial solve is correct (`reproduce/daytona/superlu.sh`).

## 0.10.1 (2026-11-24)

- Native canary tests with positive controls (`reproduce/hazy/canary.py`, `reproduce/amk/canary.py`,
  `reproduce/luce/canary.py`): Hazy's `silu_out` handoff reads stale data on an H100 in 1,000 of 1,000 generations
  before the release/acquire fix and 0 of 1,000 after; Hazy's `attn_out`, AutoMegaKernel and Lucebox did not fail.
- Magni VM rerun on 0.10: 64 racing pairs before the fix, 0 after.

## 0.10.0 (2026-11-24)

- `fence.proxy.async`: a bulk or TMA store that reads shared memory written by a warp with no proxy fence in the block
  between the write and the copy's issue is reported (`proxy_fence_missing` / `proxy_fence_present`). 49 known-answer
  checks pass on H100 (`results/tests/0.10_h100_20261124`).
- Hazy: the shared-memory pair is a second race, the QOL page finished before the consumer's `L_smem` store when
  `skip_attn_reduction` is set ([docs/findings/hazy-megakernel.md](docs/findings/hazy-megakernel.md)).

## 0.9.0 (2026-11-24)

- Warp-level ordering between blocks (launches of up to 320 blocks): a release by one thread publishes another warp's
  accesses only if that warp synchronized with it first, and an acquire by one thread orders another warp's reads only
  through a barrier or mbarrier. A missing `__syncthreads()` before a one-thread flag store, or after a one-thread
  acquire, is now reported; block-level clocks missed both (`tests/race_cases.cu` `mp_block_*`). Warps of one block are
  ordered by the shared clocks (full and named barriers, mbarriers) in global memory too. `SYNCSAN_WARP_ORDER=0` keeps
  the old per-block clocks.
- Adversarial mode enforces what it can of its legality conditions: a store smaller than 4 bytes voids the word's
  recorded value, a record read while it changes is left alone, `--sample` is ignored, the exit summary counts
  substituted words whose last write had another access width, and a warning names unseen writes. Adversarial and control cases in
  `tests/run_tests.sh`.
- Fixed: with `SYNCSAN_SHARED=0` the per-launch reset failed and nothing was checked (introduced and fixed during 0.9
  development; covered by a new test).
- Reruns on 0.9 with shared-memory checking on: Hazy (26 pairs, one shared-memory pair unexplained; every substituted
  word was last written by an access of another width), AutoMegaKernel (unchanged), cuHadron (unchanged: 9 of 21, the six scopedsync tests, 0
  false positives on single-GPU fixed builds), Lucebox on RTX 5090 (72 pairs, adversarial wrong, all same-size).
  Summaries in `results/*_0.9_*`.
- Daytona runners for the tests, Hazy, AutoMegaKernel, cuHadron, Magni VM, Lucebox and megakernel-zoo.

## 0.8.1 (2026-11-24)

Documentation corrections after a review against the run logs.

- The stale-value claim now states its conditions (same-size races, every write to the word seen).
- Limits are split into what can hide a race and what can produce a false report; new entries include the block-wide
  release and acquire, the 16-bit barrier count, unchecked concurrent kernels and grids over 4,096 blocks.
- Prior work: Barracuda (PLDI 2017) and CURD (PLDI 2018) before iGUARD; SuperCollider's cuHadron result beside syncsan's.
- Corrected numbers: Hazy fix latencies (per-container pairs, +9.0% and +9.2%), compute-sanitizer on cuHadron (5 others),
  CUTLASS 3.6.0 pairs (110). megakernel-zoo's engine departs from Hugging Face at token 13 of 16.
- `tests/run_tests.sh` finds NVBit where `syncsan build` put it.

## 0.8.0 (2026-11-24)

- One kernel at a time: a launch that starts while a checked kernel runs on another stream runs unchecked, with a
  warning. Before, its reset cleared the running kernel's state and produced false reports (Mirage MPK runs its worker
  and scheduler kernels at once). Regression test `tests/concurrent_streams.cu`, run by `tests/run_tests.sh`.
- Mirage MPK: a shared-memory race in the argmax reduction.
- Lucebox on an RTX 5090 (sm_120): adversarial wrong tokens, control bitwise, fixed build clean; 20,000 native decodes
  identical on the 5090 as on the H100.
- Daytona runners in `reproduce/daytona/`.

## 0.7.0 (2026-11-23)

- megakernel-zoo (Qwen3-8B) and Lucebox (Qwen3.5-0.8B): missing acquires after grid-counter spins, shown as wrong
  tokens in adversarial mode and fixed by a fence after the spin; Lucebox's plain-store counter reset. Results and
  reproductions.
- `SYNCSAN_SKIP_OPS` documented.
- The source distribution includes the CUDA sources, so `python -m build` builds the wheel.

## 0.6.0 (2026-11-23)

- One race record per instruction pair, deduplicated on the GPU. The record buffer used to fill with repeats of the
  first pairs, so later pairs went unprinted; Hazy now shows 25 pairs, among them the handoff of Megakernels#15.
- CTA-scope fences (`MEMBAR.ALL.CTA`) no longer count as releases or acquires between blocks.
- SuperLU_DIST (an incomplete fix) and CUTLASS Stream-K (a known bug, flagged and cleared) results and reproductions.

## 0.5.0 (2026-11-23)

- Adversarial mode replaces each eligible load and performs it itself, so it covers any plain or relaxed global load,
  not only loads that overwrite their own address register.
- AutoMegaKernel: adversarial mode makes `--verify` fail; an acquire in its counter wait fixes it.
- Source chains are computed once per module (a megakernel with thousands of linked functions timed out before).

## 0.4.0 (2026-11-23)

First public release.

- Happens-before checking of global memory between thread blocks: release/acquire, fences, `fence.sc`, atomics.
- Shared memory between warps: full and named barriers, mbarrier arrive and `try_wait`.
- Async copies as copy-engine accesses: TMA tensor loads, stores and reductions (decoded from `cuTensorMapEncodeTiled`),
  `cp.async.bulk`, `cp.async`.
- Adversarial mode (`SYNCSAN_ADVERSARIAL=1`) and its control.
- H100 (sm_90) and B200 (sm_100); 37 known-answer cases.
- `pip` package with `syncsan build` and `syncsan run`.
