# What the formal check changed in syncsan (0.11, private)

**H100, Nov 30 (two runs, `daytona/gpu_all.sh`, `daytona/gpu_rerun.sh`, ~30 min of GPU):** 78/81 tests agree with
Dartagnan (PTX 7.5); the 3 left are binary limits (`smem_flag_no_acquire`, `reset_after_own_rmw_weakread`,
`smem_write_after_flag_release`). All 12 class-J tests agree once the .SYS fence fix is in. Known-answer tests 57/58
(`bulk_store_smem_racy` regressed from 0.10.6; fixed after the run, not yet rerun: Fixed 7); ptx-puzzles 14/14 wrong
answers fail, 7/7 right pass, puzzle 7 as given 3 pairs in each of 5 runs; Ginkgo 0 pairs and correct adversarially;
MAGMA 4 pairs, adversarial LU error 1.7e6; PDL repro 8 pairs, 16/256 rows wrong; RPK 0; GaloisGPU original 2,
rel_only 2, acq / acq_hubpre / fixed 0; Lucebox AtomicGridSync 2, with the acquire 0; SuperLU_DIST 587f38f 4 pairs
(adversarial error 0.75), 239280c 0. WarpCore didn't build (its clone gave no `cuda_helpers.cuh`), megabake crashed
under syncsan (below).

**Where it stands (T4, Nov 29-30):** on 69 litmus tests, syncsan agrees with Dartagnan's verdict (PTX 7.5; 6.0 gives the
same verdicts) on 52/67 for public 0.10.5, 52/67 for 0.10.6, and 64/69 for 0.11. Of the 5 left, 2 are an open bug,
2 can't be seen in a binary and 1 is an approximation 0.11 makes (below). In adversarial mode, 19 of the 20 outcomes it
produced on racy tests are ones the model allows; the one it doesn't is the open bug's false report. On real code
0.11 keeps every earlier verdict checked here: SuperLU_DIST 4 pairs on 587f38f and 0 on 239280c, GaloisGPU's barrier
variants as the formal verdict (original and rel_only racy, the three fixed ones clean), Lucebox's AtomicGridSync 2
pairs original and 0 with the acquire, the PDL repro 8; Ginkgo goes from 4 false pairs to 0 and its adversarial LU is
correct; 40/40 known-answer tests on a T4; every ptx-puzzle fails as given and passes solved (puzzle 7 reworked).
Not checked yet on an H100: the sm_90 cases (TMA, mbarriers), Hazy, Mirage, megakernel-zoo, CUTLASS.

Each change below came from a disagreement between syncsan and Dartagnan on the litmus suite, or from a false report on
real code that the suite then reproduced. The suite's table (AGREEMENT.md) has the before and after.

## Fixed

1. **A plain access after the thread's own RMW of the word (0.10.6).** The last arriver of Lucebox's grid barrier
   resets the counter with a plain store after its own `atomicAdd` returned `nblocks - 1`. Its RMW observed every other
   arrival, so causality order puts the reset after them; syncsan reported it. Test: `reset_after_own_rmw`.
2. **Flags between the warps of one block.** syncsan modeled ordering between warps only through barriers and
   mbarriers, and ignored CTA-scope fences entirely, so every intra-block flag handoff was a false report: Ginkgo's
   sync-free scheduler (its local dependencies use `st.release.cta.shared` / `ld.acquire.cta.shared`), where adversarial
   mode then broke a correct LU. Now a fence of any scope followed by a strong global store, an atomic, or any shared
   store is a release through that location for the warps of the block, and a strong global load followed by a fence,
   any shared load, or a CTA-scoped strong global load of a released location is an acquire. Tests: `smem_flag_*`,
   `gmem_intrablock_*`.
3. **CTA scope between blocks.** `.cta`-scoped strong accesses (SASS `.STRONG.CTA`, `.STRONG.SM` on sm_90) were treated
   as synchronizing with any block, which hid races: a `.cta` access is morally strong only with its own block, and a
   `.cta` store or load is no release or acquire for another block. Tests: `mp_cta_scope`, `mp_cta_flag_gpu_fence`,
   `strong_cta_vs_strong_other_block`.
4. **Shared atomics the hardware lacks.** A 64-bit add, float add or max on shared memory compiles to a load and a
   compare-and-swap loop (`LDS; ATOMS.CAST.SPIN`). syncsan checked the load as a plain read against the other warps'
   CAS (WarpCore's `size()`); the load is now part of the atomic. Tests: `smem_atomic_add64`, `smem_atomic_max64`.

5. **The acquire took the location's clock at the fence, not at the load (Haining Tong's review, Nov 30).** A strong
   load followed later by a fence joined whatever the location held when the fence ran, so a release that landed
   between the load and the fence was acquired too. That hides a race (`acquire_reads_initial_value`,
   `acquire_reads_older_release`: the reader never synchronized with the late releaser) and, when the late release
   is a plain store that replaces the clock, also loses the release the load did read and reports a false pair
   (`acquire_reads_older_release_x_only`). Now each strong load records its location's version and the time
   (`pending_vt`), a location keeps its clock from before its last release, and the fence joins that earlier clock
   when the last release ran more than `SYNCSAN_ACQ_SLACK_US` (default 20) after the load's check: the load, which
   issues right after its check, can't have read it. A release inside that window is still acquired (syncsan doesn't
   see the value the load returned), and with two or more late releases the fence joins the clock before the last of
   them. Cost: one sync-table lookup and a timer read per strong load, a copy of the clock per release, and half as
   many locations fit in the clock pool. `SYNCSAN_ACQ_SLACK_US=0` restores the old rule. Built for sm_75 and sm_90;
   not yet run on a GPU.

6. **st.release.sys, fence.acq_rel.sys and fence.sc.sys made no release (the open bug since 0.10.5).** H100 debug
   prints: the call NVBit places right after `MEMBAR.ALL.SYS` or `MEMBAR.SC.SYS` never runs (no fence print, `fenced`
   0 at the store), while the one after `MEMBAR.ALL.GPU` does. The call now goes after the `ERRBAR` / `CGAERRBAR` that
   follow a `.SYS` MEMBAR, with the MEMBAR's guard (`SYNCSAN_SYS_FENCE=1`; 2 = before the next instruction, also
   works; 0 = the old placement). The first version passed the MEMBAR's raw predicate from the ERRBAR and segfaulted the
   host inside megabake's torch.compile (fence instrumentation only, 0.10.6 fine); it now uses the ERRBAR's own guard
   when it matches the MEMBAR's and inverts an `@!P` guard otherwise (`FENCE_NEG_GUARD`). H100 run 5: megabake runs,
   the sys tests stay at 0 pairs. H100: `mp_sys_scope`, `mp_sys_release_gpu_acquire`, `rel_fence_acqrel_sys`,
   `sc_fence_sys_vs_gpu` go from 1 pair each to 0, the `.gpu` controls stay 0.
7. **fence.proxy.async's MEMBAR taken as a fence.acq_rel.cta.** `fence.proxy.async.shared::cta` compiles to
   `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` on sm_90; 0.11's flag rule made each warp's next shared store a flag release,
   which hid known-answer case `bulk_store_smem_racy` (0 pairs; 0.10.6: 2). A `MEMBAR.*.CTA` right before
   `FENCE.VIEW.ASYNC` is no longer instrumented. H100 run 3: known-answer tests 58/58, suite still 78/81.

## Haining Tong's review of docs/how-it-works.md (Nov 30)

He named four rules the public docs state wrongly. Each now has litmus tests whose Dartagnan verdict turns on the rule
(class J of the suite; all twelve verdicts as expected on PTX 6.0, 7.5 and stock 7.5):

| Point | The rule as the PTX ISA states it | syncsan 0.11 | Tests (Dartagnan) |
|---|---|---|---|
| (a) | A release pattern is a release operation, or `fence.sc` / `fence.acq_rel` followed by a strong write or RMW of the location; the fence must be morally strong with the acquirer (scope including it), and the release covers what is ordered before the fence | code right, docs wrong: `MEMBAR.*.CTA` is FENCE_CTA, no edge between blocks (`syncsan.cu`), and since 0.10.3 a release publishes the block clock as of its fence (`fenced`) | `rel_fence_cta_rmw_xblock` racy, `rel_fence_sc_cta_xblock` racy, `rel_publishes_before_fence_only` racy, `rel_fence_acqrel_sys` clean |
| (b) | A load reading through a chain of RMWs synchronizes with every release in the chain (observation order goes through RMWs) | code right, docs wrong: an atomic release joins the location's clock (atomicMax), a plain strong store replaces it (`inject_funcs.cu`) | `rmw_chain_two_releases` clean |
| (c) | The acquire synchronizes with the release whose write its read observed | **code fixed** (item 5) | `acquire_reads_initial_value` racy, `acquire_reads_older_release` racy, `acquire_reads_older_release_x_only` clean |
| (d) | Two `fence.sc` synchronize (in fence-SC order) only when each is in the other's scope | code right, docs wrong: `fence.sc.cta` compiles to `MEMBAR.SC.CTA`, which is FENCE_CTA and never joins the SC clock; `fence.sc.gpu` and `.sys` (`MEMBAR.SC.GPU`, `.SYS`) share one launch-wide SC clock, right because a launch runs on one GPU, so gpu and sys scopes include each other | `sc_fence_cta_xblock` racy, `sc_fence_gpu_vs_cta` racy, `sc_order_cta_fences` racy, `sc_fence_sys_vs_gpu` clean |

SASS checked on CPU with ptxas 12.9 for sm_75, sm_80 and sm_90: `fence.sc.cta` -> `MEMBAR.SC.CTA`, `fence.acq_rel.cta`
-> `MEMBAR.ALL.CTA`, `fence.sc.gpu` / `.sys` -> `MEMBAR.SC.GPU` / `.SYS; ERRBAR; CCTL.IVALL`, `fence.acq_rel.gpu` /
`.sys` -> `MEMBAR.ALL.GPU` / `.SYS; ERRBAR; CCTL.IVALL`. The syncsan verdicts on these tests wait for a GPU run
(class J of `run_syncsan.sh`). H100 (run 2): all twelve agree with Dartagnan. With `SYNCSAN_ACQ_SLACK_US=0` (the old
rule) `acquire_reads_initial_value` reports 0 pairs (the race is missed) and `acquire_reads_older_release_x_only` 1
(a false pair); with the fix 1 and 0.

## What a binary can't show (documented, not fixable at the SASS level)

- **Strength of shared accesses.** `ld.acquire.cta.shared`, `ld.relaxed.cta.shared`, `ld.volatile.shared` and a weak
  `ld.shared` all compile to the same `LDS`; the stores likewise to `STS`. syncsan gives every shared load of a released
  location the benefit of the doubt (an acquire), so it can't report a consumer that forgot the acquire on a shared flag
  (`smem_flag_no_acquire`). It still reports a producer that forgot the release, and every unsynchronized data access.
  The same holds for `ld.acquire.cta` and `ld.relaxed.cta` on global memory (both `LDG.E.STRONG.SM`).
- **`ld.global.cg` is weak in PTX** but compiles to `LDG.E.STRONG.GPU`, the instruction `ld.relaxed.gpu` compiles to,
  so syncsan treats a `.cg` poll as strong (`reset_after_own_rmw_weakread`; GaloisGPU's barrier polls this way).
- **The first shared store after a fence is taken as a release.** If that store is data rather than a flag, a read of
  it by another warp counts as an acquire, which can hide a race on that word.

## Open

- **megabake (resolved Dec 1):** the crash was syncsan's (Fixed 6). H100 run 6, megabake 85a196b, `tools/syncsan_check.sh`
  on test_task26_attention.py and test_static_cache_decode.py: 510 instrumented launches of `megabake_kernel`, 0
  racing pairs, 6 passed, 18 skipped (as natively), and the same 6 pass under `SYNCSAN_ADVERSARIAL=1` (exact
  comparisons). Caveats: 12,100 accesses went untracked (shadow full), and one test is deselected because
  torch.profiler sees no CUDA events under NVBit.
- **A warp's accesses after a flag release count as released** until its next barrier (`smem_write_after_flag_release`).
  The precise rule, ticking the warp's own clock after the release as a vector-clock release does, made puzzle 7's
  correct grid barrier and the PDL repro report one false pair each, through an interaction with the warp-level
  coverage of block releases not yet found. It stays off (`SYNCSAN_FLAGDBG=16` turns it on) until that is understood.
  H100 (Nov 30): puzzle 7's solution reports 0 pairs with the tick off and 1 with it on; `why_unordered` says the
  reading warp acquired the release (tag matches) but its coverage of the writing warp is one short (cov 3, access
  stamped 4): the writer's access came after its own flag tick and before the barrier that should carry it into the
  releasing warp's row. Not found by reading (Nov 30): with the tick on, the releasing warp's own clock entry rises before the release's
  coverage record (`rel_cover`) reads it, which can only add coverage, never remove it, so the false pair must come
  from a path where a covered access is stamped after the tick (a later fence's carry-over in `rel_cover`, or the
  wrow join in `flag_acquire`). The debug build's `why_unordered` print (`SYNCSAN_FLAGDBG=80`) on puzzle 7 and the PDL
  repro is staged in the next GPU job.

## What one execution can't show

- **fence.sc order.** Two `fence.sc` are ordered in every execution, but which comes first can differ from run to run.
  A race that exists only when the reader's fence comes first (`last_block_sc_order`, CUDA's threadFenceReduction
  shape) is reported only in runs where it did.

## Not covered by the formal check

Dartagnan's PTX models have no async proxy, mbarriers, TMA or `cp.async`, so syncsan's rules for those are checked only
by its known-answer tests (`tests/run_tests.sh`) and the projects it was run on. Named barriers with a thread count are
in the PTX litmus dialect but left out: their quorum semantics in Dat3M didn't match the ISA's in a quick check.
