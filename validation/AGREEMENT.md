# syncsan against the PTX memory model

Each test is one PTX litmus program, generated twice from `suite.py`: as a litmus test for Dartagnan and as a CUDA
kernel for syncsan (`cuda/suite.cu`). Dartagnan checks every execution the PTX 6.0 and 7.5 models allow for a data
race (`cat/ptx-v*-race.cat`: the ISA's definition); syncsan runs the kernel once on a GPU and reports the racing pairs
of that execution. A test agrees when both say racy or both say clean. The models are Dat3M's, with fence.sc
allowed in release and acquire patterns as NVIDIA's own model has it (`cat/`).

- **t4_0.10.5**: 52/66 valid verdicts agree with Dartagnan (PTX 7.5); 1 invalid, 14 missing
- **t4_0.10.6**: 52/66 valid verdicts agree with Dartagnan (PTX 7.5); 1 invalid, 14 missing
- **t4_0.11**: 63/67 valid verdicts agree with Dartagnan (PTX 7.5); 2 invalid, 12 missing
- **h100_0.11**: 78/81 valid verdicts agree with Dartagnan (PTX 7.5); 0 invalid, 0 missing
- **h100_0.11.3**: 78/81 valid verdicts agree with Dartagnan (PTX 7.5); 0 invalid, 0 missing
- PTX 6.0 and 7.5 give the same verdict on 81/81 tests
- Dat3M's stock 7.5 model, where fence.sc forms no release or acquire pattern, differs on 1 test(s): mp_fence_then_ld_acquire

| class | test | rule | Dartagnan 6.0 / 7.5 | syncsan t4_0.10.5 | syncsan t4_0.10.6 | syncsan t4_0.11 | syncsan h100_0.11 | syncsan h100_0.11.3 | archived register query (PTX 7.5) |
|---|---|---|---|---|---|---|---|---|---|
| A cross-block MP | `mp_relaxed_flag` | a relaxed flag orders nothing | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `mp_release_acquire` | st.release / ld.acquire | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_fence_sc` | fence.sc + relaxed flag on both sides (__threadfence) | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_fence_acqrel` | fence.acq_rel + relaxed flag on both sides | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_volatile_fence` | volatile flag + __threadfence on both sides | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_release_only` | release without an acquire | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `mp_acquire_only` | acquire without a release | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `mp_volatile_spin_nofence` | release fence, volatile spin, no fence after (Lucebox, zoo) | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `mp_rmw_fenced` | fence + atomicAdd / atomicAdd(0) poll + fence | clean* / clean* | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_rmw_relaxed` | atomicAdd(c, 0) poll is relaxed (AutoMegaKernel) | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `mp_atom_acqrel` | atom.acq_rel on both sides (Magni) | clean* / clean* | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_red_release` | red.release / ld.acquire (Hazy fix) | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_sys_scope` | release.sys / acquire.sys | clean / clean | **racy (1) ✗** | **racy (1) ✗** | **racy (1) ✗** | clean (0) | clean (0) | **forbidden ✗** |
|  | `mp_atom_release_acquire` | atom.release add / atom.acquire poll | clean* / clean* | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_fence_then_ld_acquire` | fence.sc + relaxed store against ld.acquire | clean / clean (stock Dat3M: racy) | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `mp_sys_release_gpu_acquire` | release.sys against acquire.gpu | clean / clean | not run | not run | missing outcome | clean (0) | clean (0) |  |
|  | `mp_gpu_release_sys_acquire` | release.gpu against acquire.sys | clean / clean | not run | not run | missing outcome | clean (0) | clean (0) |  |
|  | `mp_cta_scope` | release.cta / acquire.cta between blocks: scope too narrow | racy / racy | racy (1) | racy (1) | racy (3) | racy (3) | racy (3) |  |
|  | `mp_cta_fence` | fence.acq_rel.cta between blocks: scope too narrow | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `mp_cta_flag_gpu_fence` | gpu fences but a .cta-scoped flag between blocks | racy / racy | spin timeout | spin timeout | racy (2) | racy (2) | racy (2) |  |
| B pair kinds | `ww_unordered` | write-write, no synchronization | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) |  |
|  | `ww_ordered` | write-write ordered by release/acquire | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `war_unordered` | read then write, the reader publishes nothing | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) |  |
|  | `war_ordered` | read then write, ordered by release/acquire | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `atomics_only` | only atomics on the word | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `strong_vs_weak` | a relaxed store against a weak load | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `strong_vs_strong` | relaxed against relaxed: morally strong | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `strong_cta_vs_strong_other_block` | relaxed.cta against relaxed from another block: not morally strong | racy / racy | **clean (0) ✗** | **clean (0) ✗** | racy (1) | racy (1) | racy (1) | allowed |
| C transitivity | `wrc_release_chain` | release/acquire chain through a middle block | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `wrc_middle_relaxed` | the middle block forwards with a relaxed store | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `release_sequence_rmw` | an RMW by another block continues the release sequence | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `sc_fence_cumulative` | every thread fence.sc, barrier, thread 0 publishes (GaloisGPU entry) | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `acqrel_fence_not_cumulative` | the same with fence.acq_rel: the writer's fence is before the barrier | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `galois_exit_noacquire` | thread 0 polls, barrier, other warp reads; no fence after the poll | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `galois_exit_fixed` | the same with fence.sc after the poll | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
| D block coverage | `block_release_after_barrier` | other warp writes, barrier, thread 0 releases | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `block_release_no_barrier` | other warp writes, no barrier before thread 0's release | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `block_acquire_then_barrier` | thread 0 acquires, barrier, other warp reads | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `block_acquire_no_barrier` | thread 0 acquires, other warp reads with no barrier | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
| E observation | `reset_after_own_rmw` | the last arriver's RMW saw every ticket; plain reset after it (Lucebox) | clean* / clean* | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `reset_after_own_read` | a strong read saw the other block's write; plain write after it | clean / clean | **racy (1) ✗** | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `reset_by_other_thread` | a block that observed nothing resets the counter | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) |  |
|  | `reset_after_own_rmw_weakread` | observation needs a strong read: a weak read first is racy | racy / racy | racy (1) | **clean (0) ✗** | **clean (0) ✗** | **clean (0) ✗** | **clean (0) ✗** |  |
| F intra-block shared | `smem_barrier` | bar.sync orders the warps | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `smem_unordered` | no synchronization | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
|  | `smem_ww_unordered` | write-write, no synchronization | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) |  |
|  | `smem_war_barrier` | read, barrier, write | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `smem_flag_release_acquire` | st.release.cta / ld.acquire.cta flag (Ginkgo's local status) | clean / clean | **racy (2) ✗** | **racy (2) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `smem_flag_fence_volatile` | volatile flag + __threadfence_block on both sides | clean / clean | **racy (3) ✗** | **racy (3) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `smem_flag_fence_acqrel_relaxed` | fence.acq_rel.cta + relaxed.cta flag (Ginkgo's membar + store) | clean / clean | **racy (3) ✗** | **racy (3) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `smem_flag_no_release` | relaxed flag, no fence before it | racy / racy | racy (2) | racy (2) | racy (2) | racy (3) | racy (3) |  |
|  | `smem_flag_no_acquire` | release, then a relaxed load with no fence (same SASS as an acquire) | racy / racy | racy (2) | racy (2) | **clean (0) ✗** | **clean (0) ✗** | **clean (0) ✗** |  |
|  | `smem_write_after_flag_release` | the releasing warp writes the data again after the flag | racy / racy | racy (2) | racy (2) | **clean (0) ✗** | **clean (0) ✗** | **clean (0) ✗** |  |
|  | `smem_atomic_flag` | fence + atom.add flag, atom poll + fence | clean* / clean* | **racy (1) ✗** | **racy (1) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `smem_atomic_add64` | 64-bit atomicAdd from several warps, barrier, read (WarpCore size()) | clean / clean | **racy (6) ✗** | **racy (6) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `smem_atomic_max64` | 64-bit atomicMax (a CAS loop) from several warps, barrier, read | clean / clean | **racy (5) ✗** | **racy (5) ✗** | clean (0) | clean (0) | clean (0) |  |
| G intra-block global | `gmem_intrablock_release_acquire_gpu` | st.release.gpu / ld.acquire.gpu between warps of one block | clean / clean | **racy (1) ✗** | **racy (1) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `gmem_intrablock_release_acquire_cta` | st.release.cta / ld.acquire.cta between warps of one block | clean / clean | **racy (1) ✗** | **racy (1) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `gmem_intrablock_fence_cta` | fence.sc.cta + volatile flag between warps of one block | clean / clean | **racy (1) ✗** | **racy (1) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `gmem_intrablock_relaxed` | relaxed flag, no fences, between warps of one block | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
| G2 mixed chains | `chain_intrablock_then_xblock` | warp flag inside block 0, then a gpu release to block 1 | clean / clean | **racy (3) ✗** | **racy (3) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `chain_xblock_then_intrablock` | gpu release to block 1, then a warp flag inside block 1 | clean / clean | **racy (3) ✗** | **racy (3) ✗** | clean (0) | clean (0) | clean (0) |  |
|  | `chain_xblock_then_intrablock_nofence` | the same, but the second warp's flag has no release | racy / racy | racy (3) | racy (3) | racy (3) | racy (3) | racy (3) | allowed |
| F intra-block shared | `smem_named_barrier` | bar.sync 1 between the two warps | clean / clean | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
| H spinlock | `spinlock_fenced` | fence after the lock and before the unlock | clean* / clean* | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `spinlock_no_release` | no fence before the unlock | racy / racy | racy (2) | racy (2) | racy (2) | racy (2) | racy (2) | allowed |
|  | `spinlock_no_acquire` | no fence after the lock | racy / racy | racy (2) | racy (2) | racy (2) | racy (2) | racy (2) | allowed |
| I last block | `last_block_reader_fenced` | writer fence + ticket; last block takes its ticket, then fences | clean* / clean* | clean (0) | clean (0) | clean (0) | clean (0) | clean (0) |  |
|  | `last_block_sc_order` | the reader's only fence comes before its ticket (CUDA threadFenceReduction) | racy / racy | racy (1) | racy (1) | racy (1) | racy (1) | racy (1) | allowed |
| J PTX rule wording | `rel_fence_cta_rmw_xblock` | (a) fence.acq_rel.cta + atomic flag: no release for another block | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `rel_fence_sc_cta_xblock` | (a) fence.sc.cta + relaxed flag: no release for another block | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `rel_publishes_before_fence_only` | (a) a write between the fence and the flag store isn't released | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `rel_fence_acqrel_sys` | (a) fence.acq_rel.sys + relaxed flag (MEMBAR.ALL.SYS without st.release) | clean / clean | not run | not run | not run | clean (0) | clean (0) |  |
|  | `rmw_chain_two_releases` | (b) two blocks release through fence + atomicAdd; a third reads the second's | clean / clean | not run | not run | not run | clean (0) | clean (0) |  |
|  | `acquire_reads_initial_value` | (c) the load reads f = 0; block 1's release of f lands before the fence | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `acquire_reads_older_release` | (c) the load reads block 0's release; block 2's lands before the fence | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `acquire_reads_older_release_x_only` | (c) the same, reading only x: synchronized with block 0 | clean / clean | not run | not run | not run | clean (0) | clean (0) |  |
|  | `sc_fence_cta_xblock` | (d) fence.sc.cta on both sides, different blocks | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `sc_fence_gpu_vs_cta` | (d) fence.sc.gpu against fence.sc.cta in another block | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |
|  | `sc_fence_sys_vs_gpu` | (d) fence.sc.sys against fence.sc.gpu: scopes include each other | clean / clean | not run | not run | not run | clean (0) | clean (0) |  |
|  | `sc_order_cta_fences` | (d) last-block ticket with fence.sc.cta on both sides: no SC-order sync across blocks | racy / racy | not run | not run | not run | racy (1) | racy (1) |  |

clean* = no race in any execution within Dartagnan's loop bound (4); the spin loops in those tests are RMWs,
which Dartagnan can't prove terminate. ✗ = disagrees with PTX 7.5.

The last column is from `dartagnan_adv.tsv` (archived T4 0.11 register queries only). It does not score H100 outcomes.

## Known disagreements

- `smem_flag_no_acquire`: ld.relaxed.cta.shared and ld.acquire.cta.shared compile to the same LDS: syncsan can't see the missing acquire
- `reset_after_own_rmw_weakread`: ld.global.cg is weak in PTX but compiles to LDG.E.STRONG.GPU, the same instruction as ld.relaxed.gpu
- `smem_write_after_flag_release`: 0.11 counts a warp's accesses after a flag release, up to its next barrier, as released (the precise version reported false pairs; see CHANGES_0.11.md)
- `last_block_sc_order`: racy only in executions where the reader's fence.sc comes first in the SC order; syncsan checks the one execution it sees
