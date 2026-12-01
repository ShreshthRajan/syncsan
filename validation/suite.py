"""The litmus suite: one entry per syncsan rule or pair kind, written once and generated two ways.

Each test is a list of threads. A thread is (cta, [ops]); threads with the same cta are different warps of one block.
Ops use PTX litmus syntax as Dartagnan reads it, with four extensions that only change the CUDA side:
  delay N                     litmus: nothing; CUDA: the warp waits N microseconds (globaltimer), to make the execution
                              the test is about the one the GPU runs (an order the model allows but doesn't force)
  ld.volatile / st.volatile   litmus: ld.relaxed.sys / st.relaxed.sys (PTX treats volatile as relaxed.sys); CUDA: .volatile
  atom.<sem>.<scope>.add64    litmus: .add; CUDA: atomicAdd on a 64-bit word (shared: the compiler's CAS loop)
  atom.<sem>.<scope>.max64    litmus: .add of 0 (a strong RMW); CUDA: atomicMax on a 64-bit word (CAS loop)
`space` says where each location lives: "global" (default) or "shared" (all its threads must be in one cta).
`expect` is the verdict we wrote down from the PTX model before running anything; Dartagnan's verdict is the oracle,
and gen.py stops if the two differ, so a typo in a test can't pass as a finding.
`class` groups the tests in the agreement table.
"""

def spin(label, reg, ld, loc, until=None):
    # spin until loc != 0 (or == until)
    rd = f"{ld} {reg}, {loc}" + (", 0" if ld.startswith("atom") else "")
    if until is None:
        return [f"{label}:", rd, f"beq {reg}, 0, {label}"]
    return [f"{label}:", rd, f"bne {reg}, {until}, {label}"]

T = []
def test(name, cls, rule, expect, threads, space=None, note=""):
    T.append(dict(name=name, cls=cls, rule=rule, expect=expect, threads=threads, space=space or {}, note=note))

# ---------------- A. message passing between blocks (global memory) ----------------
P = lambda *ops: list(ops)
test("mp_relaxed_flag", "A cross-block MP", "a relaxed flag orders nothing", "racy",
     [(0, P("st.weak x, 1", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["ld.weak r1, x"])])
test("mp_release_acquire", "A cross-block MP", "st.release / ld.acquire", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("mp_fence_sc", "A cross-block MP", "fence.sc + relaxed flag on both sides (__threadfence)", "clean",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])
test("mp_fence_acqrel", "A cross-block MP", "fence.acq_rel + relaxed flag on both sides", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.gpu", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.acq_rel.gpu", "ld.weak r1, x"])])
test("mp_volatile_fence", "A cross-block MP", "volatile flag + __threadfence on both sides", "clean",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.volatile f, 1")), (1, spin("LC10", "r0", "ld.volatile", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])
test("mp_release_only", "A cross-block MP", "release without an acquire", "racy",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["ld.weak r1, x"])])
test("mp_acquire_only", "A cross-block MP", "acquire without a release", "racy",
     [(0, P("st.weak x, 1", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("mp_volatile_spin_nofence", "A cross-block MP", "release fence, volatile spin, no fence after (Lucebox, zoo)", "racy",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.volatile f, 1")), (1, spin("LC10", "r0", "ld.volatile", "f") + ["ld.weak r1, x"])])
test("mp_rmw_fenced", "A cross-block MP", "fence + atomicAdd / atomicAdd(0) poll + fence", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.gpu", "atom.relaxed.gpu.add r0, f, 1")),
      (1, spin("LC10", "r1", "atom.relaxed.gpu.add", "f") + ["fence.acq_rel.gpu", "ld.weak r2, x"])])
test("mp_rmw_relaxed", "A cross-block MP", "atomicAdd(c, 0) poll is relaxed (AutoMegaKernel)", "racy",
     [(0, P("st.weak x, 1", "fence.acq_rel.gpu", "atom.relaxed.gpu.add r0, f, 1")),
      (1, spin("LC10", "r1", "atom.relaxed.gpu.add", "f") + ["ld.weak r2, x"])])
test("mp_atom_acqrel", "A cross-block MP", "atom.acq_rel on both sides (Magni)", "clean",
     [(0, P("st.weak x, 1", "atom.acq_rel.gpu.add r0, f, 1")),
      (1, spin("LC10", "r1", "atom.acq_rel.gpu.add", "f") + ["ld.weak r2, x"])])
test("mp_red_release", "A cross-block MP", "red.release / ld.acquire (Hazy fix)", "clean",
     [(0, P("st.weak x, 1", "red.release.gpu.add f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("mp_sys_scope", "A cross-block MP", "release.sys / acquire.sys", "clean",
     [(0, P("st.weak x, 1", "st.release.sys f, 1")), (1, spin("LC10", "r0", "ld.acquire.sys", "f") + ["ld.weak r1, x"])])
test("mp_atom_release_acquire", "A cross-block MP", "atom.release add / atom.acquire poll", "clean",
     [(0, P("st.weak x, 1", "atom.release.gpu.add r0, f, 1")),
      (1, spin("LC10", "r1", "atom.acquire.gpu.add", "f") + ["ld.weak r2, x"])])
test("mp_fence_then_ld_acquire", "A cross-block MP", "fence.sc + relaxed store against ld.acquire", "clean",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("mp_sys_release_gpu_acquire", "A cross-block MP", "release.sys against acquire.gpu", "clean",
     [(0, P("st.weak x, 1", "st.release.sys f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("mp_gpu_release_sys_acquire", "A cross-block MP", "release.gpu against acquire.sys", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.sys", "f") + ["ld.weak r1, x"])])
test("mp_cta_scope", "A cross-block MP", "release.cta / acquire.cta between blocks: scope too narrow", "racy",
     [(0, P("st.weak x, 1", "st.release.cta f, 1")), (1, spin("LC10", "r0", "ld.acquire.cta", "f") + ["ld.weak r1, x"])])
test("mp_cta_fence", "A cross-block MP", "fence.acq_rel.cta between blocks: scope too narrow", "racy",
     [(0, P("st.weak x, 1", "fence.acq_rel.cta", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.acq_rel.cta", "ld.weak r1, x"])])
test("mp_cta_flag_gpu_fence", "A cross-block MP", "gpu fences but a .cta-scoped flag between blocks", "racy",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.relaxed.cta f, 1")), (1, spin("LC10", "r0", "ld.relaxed.cta", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])

# ---------------- B. pair kinds ----------------
test("ww_unordered", "B pair kinds", "write-write, no synchronization", "racy",
     [(0, P("st.weak x, 1")), (1, P("st.weak x, 2"))])
test("ww_ordered", "B pair kinds", "write-write ordered by release/acquire", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["st.weak x, 2"])])
test("war_unordered", "B pair kinds", "read then write, the reader publishes nothing", "racy",
     [(0, P("ld.weak r0, x", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r1", "ld.relaxed.gpu", "f") + ["st.weak x, 2"])])
test("war_ordered", "B pair kinds", "read then write, ordered by release/acquire", "clean",
     [(0, P("ld.weak r0, x", "st.release.gpu f, 1")), (1, spin("LC10", "r1", "ld.acquire.gpu", "f") + ["st.weak x, 2"])])
test("atomics_only", "B pair kinds", "only atomics on the word", "clean",
     [(0, P("atom.relaxed.gpu.add r0, x, 1")), (1, P("atom.relaxed.gpu.add r1, x, 1"))])
test("strong_vs_weak", "B pair kinds", "a relaxed store against a weak load", "racy",
     [(0, P("st.relaxed.gpu x, 1")), (1, P("ld.weak r0, x"))])
test("strong_vs_strong", "B pair kinds", "relaxed against relaxed: morally strong", "clean",
     [(0, P("st.relaxed.gpu x, 1")), (1, P("ld.relaxed.gpu r0, x"))])
test("strong_cta_vs_strong_other_block", "B pair kinds", "relaxed.cta against relaxed from another block: not morally strong", "racy",
     [(0, P("st.relaxed.cta x, 1")), (1, P("ld.relaxed.gpu r0, x"))])

# ---------------- C. transitivity and cumulativity ----------------
test("wrc_release_chain", "C transitivity", "release/acquire chain through a middle block", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["st.release.gpu g, 1"]),
      (2, spin("LC20", "r1", "ld.acquire.gpu", "g") + ["ld.weak r2, x"])])
test("wrc_middle_relaxed", "C transitivity", "the middle block forwards with a relaxed store", "racy",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["st.relaxed.gpu g, 1"]),
      (2, spin("LC20", "r1", "ld.acquire.gpu", "g") + ["ld.weak r2, x"])])
test("release_sequence_rmw", "C transitivity", "an RMW by another block continues the release sequence", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["atom.relaxed.gpu.add r1, f, 1"]),
      (2, spin("LC20", "r2", "ld.acquire.gpu", "f", until=2) + ["ld.weak r3, x"])])
test("sc_fence_cumulative", "C transitivity", "every thread fence.sc, barrier, thread 0 publishes (GaloisGPU entry)", "clean",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "bar.cta.sync 0")),
      (0, P("fence.sc.gpu", "bar.cta.sync 0", "st.relaxed.gpu f, 1")),
      (1, spin("LC20", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])
test("acqrel_fence_not_cumulative", "C transitivity", "the same with fence.acq_rel: the writer's fence is before the barrier", "racy",
     [(0, P("st.weak x, 1", "fence.acq_rel.gpu", "bar.cta.sync 0")),
      (0, P("fence.acq_rel.gpu", "bar.cta.sync 0", "st.relaxed.gpu f, 1")),
      (1, spin("LC20", "r0", "ld.relaxed.gpu", "f") + ["fence.acq_rel.gpu", "ld.weak r1, x"])])
test("galois_exit_noacquire", "C transitivity", "thread 0 polls, barrier, other warp reads; no fence after the poll", "racy",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.relaxed.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["bar.cta.sync 0"]),
      (1, P("bar.cta.sync 0", "ld.weak r1, x"))])
test("galois_exit_fixed", "C transitivity", "the same with fence.sc after the poll", "clean",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.relaxed.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.gpu", "bar.cta.sync 0"]),
      (1, P("bar.cta.sync 0", "ld.weak r1, x"))])

# ---------------- D. a release or acquire by one warp, for its block ----------------
test("block_release_after_barrier", "D block coverage", "other warp writes, barrier, thread 0 releases", "clean",
     [(0, P("st.weak x, 1", "bar.cta.sync 0")), (0, P("bar.cta.sync 0", "fence.sc.gpu", "st.relaxed.gpu f, 1")),
      (1, spin("LC20", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])
test("block_release_no_barrier", "D block coverage", "other warp writes, no barrier before thread 0's release", "racy",
     [(0, P("st.weak x, 1")), (0, P("fence.sc.gpu", "st.relaxed.gpu f, 1")),
      (1, spin("LC20", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])
test("block_acquire_then_barrier", "D block coverage", "thread 0 acquires, barrier, other warp reads", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["bar.cta.sync 0"]), (1, P("bar.cta.sync 0", "ld.weak r1, x"))])
test("block_acquire_no_barrier", "D block coverage", "thread 0 acquires, other warp reads with no barrier", "racy",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.acquire.gpu", "f")), (1, spin("LC20", "r2", "ld.relaxed.gpu", "f") + ["ld.weak r1, x"])])

# ---------------- E. observation through a word's own RMW chain / reads ----------------
test("reset_after_own_rmw", "E observation", "the last arriver's RMW saw every ticket; plain reset after it (Lucebox)", "clean",
     [(0, P("fence.acq_rel.gpu", "atom.relaxed.gpu.add r0, c, 1")),
      (1, ["fence.acq_rel.gpu", "LC10:", "atom.relaxed.gpu.cas r1, c, 1, 2", "bne r1, 1, LC10", "st.weak c, 0"])])
test("reset_after_own_read", "E observation", "a strong read saw the other block's write; plain write after it", "clean",
     [(0, P("st.relaxed.gpu c, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "c") + ["st.weak c, 0"])])
test("reset_by_other_thread", "E observation", "a block that observed nothing resets the counter", "racy",
     [(0, P("atom.relaxed.gpu.add r0, c, 1")), (1, P("st.weak c, 0"))])
test("reset_after_own_rmw_weakread", "E observation", "observation needs a strong read: a weak read first is racy", "racy",
     [(0, P("st.relaxed.gpu c, 1")), (1, ["LC10:", "ld.weak r0, c", "beq r0, 0, LC10", "st.weak c, 0"])],
     note="the CUDA side polls with ld.global.cg, which PTX calls weak but SASS compiles to the same LDG.E.STRONG.GPU as ld.relaxed.gpu")

# ---------------- F. warps of one block, shared memory ----------------
S1 = {"x": "shared", "f": "shared", "c": "shared"}
test("smem_barrier", "F intra-block shared", "bar.sync orders the warps", "clean",
     [(0, P("st.weak x, 1", "bar.cta.sync 0")), (0, P("bar.cta.sync 0", "ld.weak r0, x"))], S1)
test("smem_unordered", "F intra-block shared", "no synchronization", "racy",
     [(0, P("st.weak x, 1")), (0, P("ld.weak r0, x"))], S1)
test("smem_ww_unordered", "F intra-block shared", "write-write, no synchronization", "racy",
     [(0, P("st.weak x, 1")), (0, P("st.weak x, 2"))], S1)
test("smem_war_barrier", "F intra-block shared", "read, barrier, write", "clean",
     [(0, P("ld.weak r0, x", "bar.cta.sync 0")), (0, P("bar.cta.sync 0", "st.weak x, 2"))], S1)
test("smem_flag_release_acquire", "F intra-block shared", "st.release.cta / ld.acquire.cta flag (Ginkgo's local status)", "clean",
     [(0, P("st.weak x, 1", "st.release.cta f, 1")), (0, spin("LC10", "r0", "ld.acquire.cta", "f") + ["ld.weak r1, x"])], S1)
test("smem_flag_fence_volatile", "F intra-block shared", "volatile flag + __threadfence_block on both sides", "clean",
     [(0, P("st.weak x, 1", "fence.sc.cta", "st.volatile f, 1")), (0, spin("LC10", "r0", "ld.volatile", "f") + ["fence.sc.cta", "ld.weak r1, x"])], S1)
test("smem_flag_fence_acqrel_relaxed", "F intra-block shared", "fence.acq_rel.cta + relaxed.cta flag (Ginkgo's membar + store)", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.cta", "st.relaxed.cta f, 1")), (0, spin("LC10", "r0", "ld.relaxed.cta", "f") + ["fence.acq_rel.cta", "ld.weak r1, x"])], S1)
test("smem_flag_no_release", "F intra-block shared", "relaxed flag, no fence before it", "racy",
     [(0, P("st.weak x, 1", "st.relaxed.cta f, 1")), (0, spin("LC10", "r0", "ld.acquire.cta", "f") + ["ld.weak r1, x"])], S1)
test("smem_flag_no_acquire", "F intra-block shared", "release, then a relaxed load with no fence (same SASS as an acquire)", "racy",
     [(0, P("st.weak x, 1", "st.release.cta f, 1")), (0, spin("LC10", "r0", "ld.relaxed.cta", "f") + ["ld.weak r1, x"])], S1,
     note="ld.relaxed.cta.shared and ld.acquire.cta.shared are the same LDS in SASS")
test("smem_write_after_flag_release", "F intra-block shared", "the releasing warp writes the data again after the flag", "racy",
     [(0, P("st.weak x, 1", "st.release.cta f, 1", "st.weak x, 2")), (0, spin("LC10", "r0", "ld.acquire.cta", "f") + ["ld.weak r1, x"])], S1,
     note="syncsan 0.11 counts a warp's accesses after a flag release as released (see CHANGES_0.11.md)")
test("smem_atomic_flag", "F intra-block shared", "fence + atom.add flag, atom poll + fence", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.cta", "atom.relaxed.cta.add r0, f, 1")),
      (0, spin("LC10", "r1", "atom.relaxed.cta.add", "f") + ["fence.acq_rel.cta", "ld.weak r2, x"])], S1)
test("smem_atomic_add64", "F intra-block shared", "64-bit atomicAdd from several warps, barrier, read (WarpCore size())", "clean",
     [(0, P("atom.relaxed.cta.add64 r0, c, 1", "bar.cta.sync 0", "ld.weak r1, c")),
      (0, P("atom.relaxed.cta.add64 r0, c, 1", "bar.cta.sync 0")), (0, P("atom.relaxed.cta.add64 r0, c, 1", "bar.cta.sync 0"))], S1)
test("smem_atomic_max64", "F intra-block shared", "64-bit atomicMax (a CAS loop) from several warps, barrier, read", "clean",
     [(0, P("atom.relaxed.cta.max64 r0, c, 1", "bar.cta.sync 0", "ld.weak r1, c")),
      (0, P("atom.relaxed.cta.max64 r0, c, 2", "bar.cta.sync 0")), (0, P("atom.relaxed.cta.max64 r0, c, 3", "bar.cta.sync 0"))], S1)

# ---------------- G. warps of one block, global memory ----------------
test("gmem_intrablock_release_acquire_gpu", "G intra-block global", "st.release.gpu / ld.acquire.gpu between warps of one block", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")), (0, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("gmem_intrablock_release_acquire_cta", "G intra-block global", "st.release.cta / ld.acquire.cta between warps of one block", "clean",
     [(0, P("st.weak x, 1", "st.release.cta f, 1")), (0, spin("LC10", "r0", "ld.acquire.cta", "f") + ["ld.weak r1, x"])])
test("gmem_intrablock_fence_cta", "G intra-block global", "fence.sc.cta + volatile flag between warps of one block", "clean",
     [(0, P("st.weak x, 1", "fence.sc.cta", "st.volatile f, 1")), (0, spin("LC10", "r0", "ld.volatile", "f") + ["fence.sc.cta", "ld.weak r1, x"])])
test("gmem_intrablock_relaxed", "G intra-block global", "relaxed flag, no fences, between warps of one block", "racy",
     [(0, P("st.weak x, 1", "st.relaxed.gpu f, 1")), (0, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["ld.weak r1, x"])])

# ---------------- G2. chains that cross between a block's warps and other blocks ----------------
S2 = {"g": "shared"}
test("chain_intrablock_then_xblock", "G2 mixed chains", "warp flag inside block 0, then a gpu release to block 1", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.cta", "st.relaxed.cta g, 1")),
      (0, spin("LC10", "r0", "ld.relaxed.cta", "g") + ["fence.acq_rel.cta", "st.release.gpu f, 1"]),
      (1, spin("LC20", "r1", "ld.acquire.gpu", "f") + ["ld.weak r2, x"])], S2)
test("chain_xblock_then_intrablock", "G2 mixed chains", "gpu release to block 1, then a warp flag inside block 1", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["fence.acq_rel.cta", "st.relaxed.cta g, 1"]),
      (1, spin("LC20", "r1", "ld.relaxed.cta", "g") + ["fence.acq_rel.cta", "ld.weak r2, x"])], S2)
test("chain_xblock_then_intrablock_nofence", "G2 mixed chains", "the same, but the second warp's flag has no release", "racy",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["st.relaxed.cta g, 1"]),
      (1, spin("LC20", "r1", "ld.relaxed.cta", "g") + ["fence.acq_rel.cta", "ld.weak r2, x"])], S2)
test("smem_named_barrier", "F intra-block shared", "bar.sync 1 between the two warps", "clean",
     [(0, P("st.weak x, 1", "bar.cta.sync 1")), (0, P("bar.cta.sync 1", "ld.weak r0, x"))], S1)

# ---------------- H. spinlock ----------------
def lockthread(acq=True, rel=True):
    return (["LC00:", "atom.relaxed.gpu.cas r0, l, 0, 1", "bne r0, 0, LC00"] + (["fence.acq_rel.gpu"] if acq else []) +
            ["ld.weak r1, x", "add r2, r1, 1", "st.weak x, r2"] + (["fence.acq_rel.gpu"] if rel else []) + ["atom.relaxed.gpu.exch r3, l, 0"])
def relabel(ops, d):
    return [o.replace("LC00", f"LC{d}0") for o in ops]
test("spinlock_fenced", "H spinlock", "fence after the lock and before the unlock", "clean",
     [(0, lockthread()), (1, relabel(lockthread(), 1))])
test("spinlock_no_release", "H spinlock", "no fence before the unlock", "racy",
     [(0, lockthread(rel=False)), (1, relabel(lockthread(rel=False), 1))])
test("spinlock_no_acquire", "H spinlock", "no fence after the lock", "racy",
     [(0, lockthread(acq=False)), (1, relabel(lockthread(acq=False), 1))])

# ---------------- I. last block (fence.sc order decides) ----------------
test("last_block_reader_fenced", "I last block", "writer fence + ticket; last block takes its ticket, then fences", "clean",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "atom.relaxed.gpu.add r0, c, 1")),
      (1, ["LC10:", "atom.relaxed.gpu.add r1, c, 0", "beq r1, 0, LC10", "fence.sc.gpu", "ld.weak r2, x"])])
test("last_block_sc_order", "I last block", "the reader's only fence comes before its ticket (CUDA threadFenceReduction)", "racy",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "atom.relaxed.gpu.add r0, c, 1")),
      (1, ["fence.sc.gpu", "LC10:", "atom.relaxed.gpu.add r1, c, 0", "beq r1, 0, LC10", "ld.weak r2, x"])],
     note="racy only in executions where the reader's fence precedes the writer's in the SC order; a dynamic checker sees one order")

# ---------------- J. the rules as the PTX ISA states them (Haining Tong's review of docs/how-it-works.md, Nov 30) ----------------
# (a) Only a fence.sc or fence.acq_rel whose scope includes the other thread makes a release (or an acquire) pattern, and
#     the release publishes what is ordered before the fence, not what comes between the fence and the store.
test("rel_fence_cta_rmw_xblock", "J PTX rule wording", "(a) fence.acq_rel.cta + atomic flag: no release for another block", "racy",
     [(0, P("st.weak x, 1", "fence.acq_rel.cta", "atom.relaxed.gpu.add r0, f, 1")),
      (1, spin("LC10", "r1", "ld.acquire.gpu", "f") + ["ld.weak r2, x"])])
test("rel_fence_sc_cta_xblock", "J PTX rule wording", "(a) fence.sc.cta + relaxed flag: no release for another block", "racy",
     [(0, P("st.weak x, 1", "fence.sc.cta", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("rel_publishes_before_fence_only", "J PTX rule wording", "(a) a write between the fence and the flag store isn't released", "racy",
     [(0, P("fence.acq_rel.gpu", "st.weak x, 1", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
test("rel_fence_acqrel_sys", "J PTX rule wording", "(a) fence.acq_rel.sys + relaxed flag (MEMBAR.ALL.SYS without st.release)", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.sys", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.acquire.gpu", "f") + ["ld.weak r1, x"])])
# (b) A load that reads through a chain of RMWs synchronizes with every release in the chain: an atomic release joins.
test("rmw_chain_two_releases", "J PTX rule wording", "(b) two blocks release through fence + atomicAdd; a third reads the second's", "clean",
     [(0, P("st.weak x, 1", "fence.acq_rel.gpu", "atom.relaxed.gpu.add r0, f, 1")),
      (1, P("st.weak y, 1", "fence.acq_rel.gpu", "atom.relaxed.gpu.add r1, f, 1")),
      (2, spin("LC20", "r2", "ld.acquire.gpu", "f", until=2) + ["ld.weak r3, x", "ld.weak r4, y"])])
# (c) The acquire synchronizes with the release whose write its load read, not with a release that lands between the load
#     and the fence. The releasing block writes f only after the reader's load of f (the reader tells it through g with a
#     relaxed store, which orders nothing), and the reader fences only after that release (delay).
test("acquire_reads_initial_value", "J PTX rule wording", "(c) the load reads f = 0; block 1's release of f lands before the fence", "racy",
     [(0, P("ld.relaxed.gpu r0, f", "st.relaxed.gpu g, 1", "delay 2000", "fence.acq_rel.gpu", "ld.weak r1, y")),
      (1, spin("LC20", "r2", "ld.relaxed.gpu", "g") + ["delay 200", "st.weak y, 1", "fence.acq_rel.gpu", "st.relaxed.gpu f, 1"])])
test("acquire_reads_older_release", "J PTX rule wording", "(c) the load reads block 0's release; block 2's lands before the fence", "racy",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.relaxed.gpu", "f", until=1) + ["st.relaxed.gpu g, 1", "delay 2000", "fence.acq_rel.gpu", "ld.weak r1, x", "ld.weak r2, y"]),
      (2, spin("LC20", "r3", "ld.relaxed.gpu", "g") + ["delay 200", "st.weak y, 1", "fence.acq_rel.gpu", "st.relaxed.gpu f, 2"])])
test("acquire_reads_older_release_x_only", "J PTX rule wording", "(c) the same, reading only x: synchronized with block 0", "clean",
     [(0, P("st.weak x, 1", "st.release.gpu f, 1")),
      (1, spin("LC10", "r0", "ld.relaxed.gpu", "f", until=1) + ["st.relaxed.gpu g, 1", "delay 2000", "fence.acq_rel.gpu", "ld.weak r1, x"]),
      (2, spin("LC20", "r3", "ld.relaxed.gpu", "g") + ["delay 200", "st.weak y, 1", "fence.acq_rel.gpu", "st.relaxed.gpu f, 2"])])
# (d) fence.sc synchronizes only with fence.sc it is morally strong with (each in the other's scope).
test("sc_fence_cta_xblock", "J PTX rule wording", "(d) fence.sc.cta on both sides, different blocks", "racy",
     [(0, P("st.weak x, 1", "fence.sc.cta", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.cta", "ld.weak r1, x"])])
test("sc_fence_gpu_vs_cta", "J PTX rule wording", "(d) fence.sc.gpu against fence.sc.cta in another block", "racy",
     [(0, P("st.weak x, 1", "fence.sc.gpu", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.cta", "ld.weak r1, x"])])
test("sc_fence_sys_vs_gpu", "J PTX rule wording", "(d) fence.sc.sys against fence.sc.gpu: scopes include each other", "clean",
     [(0, P("st.weak x, 1", "fence.sc.sys", "st.relaxed.gpu f, 1")), (1, spin("LC10", "r0", "ld.relaxed.gpu", "f") + ["fence.sc.gpu", "ld.weak r1, x"])])
test("sc_order_cta_fences", "J PTX rule wording", "(d) last-block ticket with fence.sc.cta on both sides: no SC-order sync across blocks", "racy",
     [(0, P("st.weak x, 1", "fence.sc.cta", "atom.relaxed.gpu.add r0, c, 1")),
      (1, ["LC10:", "atom.relaxed.gpu.add r1, c, 0", "beq r1, 0, LC10", "fence.sc.cta", "ld.weak r2, x"])])
