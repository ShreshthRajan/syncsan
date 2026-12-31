// Device functions NVBit injects into the instrumented kernel (see common.h for the happens-before model):
//   syncsan_bar_pre / syncsan_bar_post   before / after every BAR.SYNC, BAR.RED (BAR.ARV: before only)
//   syncsan_mbar_arrive                  before every mbarrier arrive (SYNCS.ARRIVE*)
//   syncsan_ldgsts_dst                   before every cp.async (LDGSTS), for its shared-memory destination
//   syncsan_fence                        after every MEMBAR and CCTL.IVALL
//   syncsan_mem                          before every global (or generic) load, store, atomic and cp.async source
//   syncsan_bulk_copy                    before every UBLKCP (cp.async.bulk, non-tensor, either direction)
//   syncsan_tma                          before every UTMALDG / UTMASTG / UTMAREDG (cp.async.bulk.tensor, tiled)
//   syncsan_async_wait                   after every DEPBAR (cp.async.bulk.wait_group) and mbarrier try_wait
#include <stdint.h>
#ifndef SYNCSAN_CPU_REPLAY
#include "utils/utils.h"
#include "nvbit_reg_rw.h"
#endif
#include "common.h"

// A launch's block, folded onto the S->nb blocks syncsan tracks (nb = min(blocks, MAX_CTAS)). Blocks b and b + n share a slot
// when a grid has more blocks than that: they look like one block, which only adds orderings (a missed race between the
// two, never a false one). Two blocks sharing a slot would have to be resident at once to mix their per-thread state, and
// n = 8192 is about twice the most blocks an H100 holds (132 SMs x 32).
__device__ __forceinline__ uint32_t linear_cta(const DevState* S) {
  const int4 c = get_ctaid(), n = get_nctaid();
  return (uint32_t)(c.x + n.x * (c.y + n.y * c.z)) % S->nb;
}
__device__ __forceinline__ uint32_t linear_tid() {
#ifdef SYNCSAN_CPU_REPLAY
  return replay_tid;
#else
  uint32_t tx, ty, tz, nx, ny;
  asm("mov.u32 %0, %%tid.x;" : "=r"(tx)); asm("mov.u32 %0, %%tid.y;" : "=r"(ty)); asm("mov.u32 %0, %%tid.z;" : "=r"(tz));
  asm("mov.u32 %0, %%ntid.x;" : "=r"(nx)); asm("mov.u32 %0, %%ntid.y;" : "=r"(ny));
  return tx + nx * (ty + ny * tz);
#endif
}
__device__ __forceinline__ uint32_t my_warp(const DevState* S) { return linear_cta(S) * 32 + (linear_tid() >> 5); }   // launch-wide warp id
__device__ __forceinline__ uint32_t my_thread(const DevState* S) { return linear_cta(S) * 1024 + linear_tid(); }      // launch-wide thread slot

// An access, packed: valid:1 | write:1 | sync:1 | warp-in-block:5 | block:13 | cta-scoped:1 | barrier epoch:15 | block clock:27
constexpr unsigned long long VALID = 1ull << 63, F_WRITE = 1ull << 62, F_SYNC = 1ull << 61, F_CTA = 1ull << 42;
constexpr uint32_t CLOCK_MASK = (1u << 27) - 1, EPOCH_MASK = 0x7FFF;
__device__ __forceinline__ unsigned long long pack(bool write, bool sync, uint32_t wib, uint32_t block, uint32_t epoch, uint32_t clock,
                                                   bool cta = false) {
  return VALID | (write ? F_WRITE : 0) | (sync ? F_SYNC : 0) | ((unsigned long long)(wib & 31) << 56) |
         ((unsigned long long)(block & 0x1FFF) << 43) | (cta ? F_CTA : 0) | ((unsigned long long)(epoch & EPOCH_MASK) << 27) | (clock & CLOCK_MASK);
}
// Two synchronizing (strong or atomic) accesses don't race when they are morally strong: a CTA-scoped one is morally
// strong only with an access by its own block.
__device__ __forceinline__ bool morally_strong(unsigned long long prev, unsigned long long cur) {
  if (!((prev & F_SYNC) && (cur & F_SYNC))) return false;
  return !(((prev | cur) & F_CTA) && ((prev >> 43) & 0x1FFF) != ((cur >> 43) & 0x1FFF));
}
__device__ __forceinline__ uint32_t p_wib(unsigned long long p) { return (uint32_t)(p >> 56) & 31; }
__device__ __forceinline__ uint32_t p_block(unsigned long long p) { return (uint32_t)(p >> 43) & 0x1FFF; }
__device__ __forceinline__ uint32_t p_epoch(unsigned long long p) { return (uint32_t)(p >> 27) & EPOCH_MASK; }
__device__ __forceinline__ uint32_t p_clock(unsigned long long p) { return (uint32_t)p & CLOCK_MASK; }
__device__ __forceinline__ uint32_t p_warp(unsigned long long p) { return p_block(p) * 32 + p_wib(p); }   // launch-wide, for reports

// Clocks are per block (v2): block b's row holds, for each block, the latest of its releases b has acquired. Warps of one
// block share the row, and are ordered among themselves by barrier epochs.
__device__ __forceinline__ uint32_t* clock_of(const DevState* S, uint32_t block) { return S->vc + (size_t)block * S->n; }

// Warp-level ordering between blocks (S->wo). A warp's own entry of its block's shared clock (own_s) stamps each of its
// global accesses. Each warp has its own row of what it has acquired (wrow), carried to other warps by barriers and
// mbarriers. Each release of block b records, for the block clock value k it publishes, how far each warp's accesses are
// ordered before it (relcov): its own, and other warps' up to what the releasing warp has synchronized with.
__device__ __forceinline__ uint32_t* sm_row(const DevState* S, uint32_t b, uint32_t slot);
__device__ __forceinline__ uint32_t own_s(const DevState* S, uint32_t b, uint32_t w) {
  return S->sm_vc ? *(volatile const uint32_t*)(sm_row(S, b, w) + w) : 0;
}
__device__ __forceinline__ uint32_t* wrow_of(const DevState* S, uint32_t b, uint32_t w) { return S->wrow + ((size_t)b * 32 + w) * S->n; }
__device__ __forceinline__ uint32_t* relcov_of(const DevState* S, uint32_t b, uint32_t k) {
  return S->relcov + ((size_t)b * WO_RELH + k % WO_RELH) * WO_COV;
}
__device__ void join1(const DevState* S, uint32_t* dst, const uint32_t* src) {   // one thread
  for (uint32_t i = 0; i < S->n; ++i) { const uint32_t v = *(volatile const uint32_t*)(src + i); if (v) atomicMax(dst + i, v); }
}
// The shared clock a fence word (1 + clock, FENCE_USED) stands for; 0 when there is none or it was taken without a tick.
__device__ __forceinline__ uint32_t fence_clock(uint32_t f) { f &= ~FENCE_USED; return f && f < (0xFFFFFFFFu & ~FENCE_USED) ? f - 1 : 0u; }
__device__ __forceinline__ uint32_t* snap_of(const DevState* S, uint32_t b, uint32_t w) { return S->snap + ((size_t)b * 32 + w) * (SNAP_HEAD + SM_SLOTS + S->n); }
// Warp R of block b publishes block clock value k: record in the block's ring how far each warp's accesses are ordered before
// it. Coverage is cumulative over the block's releases (an approximation that can hide a race), since a reader keeps only the
// highest value it acquired: once two releases have both returned from here, the higher one's record covers both, whatever
// order they fenced and ran in (cuOpt's correct arrival counter was reported on a T4 for lack of that, Dec 24).
//   Each release marks its record as in progress, tags it, adds its own warp's row to it and then to every record of a higher
//   value, up to the clock as it is at the end; then it takes over what the ring holds for lower values, from the nearest
//   down to the first record that is finished. Let A have the lower value. If A came to B's record after B tagged it, A
//   added its row there. If before, A's row was already in its own slot and in every record between that had its tag, and
//   each of those tagged later takes it over in turn, so B meets it at the first finished record or before. Looking only at
//   the four nearest was not enough: prism-q's correct table was reported with 32 lanes a warp releasing at once.
//   tests/cover_stress.cpp checks the promise, with releases that come more than a ring of values late.
// A record is never cleared: what it held for the value 64 before is part of what it holds now. A tag never goes back.
// at: R's own shared clock at the fence (0: as it is now). What R did between the fence and the store is not released, and since a record
// is handed on to later ones, taking R's clock at the store hid races on it one block further on.
__device__ void rel_cover(const DevState* S, uint32_t b, uint32_t R, uint32_t k, uint32_t at = 0) {
  uint32_t* c = relcov_of(S, b, k);
  const uint32_t* z = S->snap ? snap_of(S, b, R) : nullptr;   // as at the fence, when the warp has acquired something since
  const uint32_t* from = z && z[0] == k + 1 ? z + SNAP_HEAD : sm_row(S, b, R);
  uint32_t r[32];
  for (uint32_t i = 0; i < 32; ++i) r[i] = *(volatile const uint32_t*)(from + i);
  if (at && at < r[R]) r[R] = at;
  auto take = [](uint32_t* to, const uint32_t* from) {
    for (uint32_t w = 0; w < 32; ++w) { const uint32_t v = *(volatile const uint32_t*)(from + w); if (v > *(volatile const uint32_t*)(to + w)) atomicMax(to + w, v); }
  };
  atomicAdd(c + 33, 1u);
  __threadfence();
  atomicMax(c + 32, k + 1);
  __threadfence();
  take(c, r);
  __threadfence();
  uint32_t last = *(volatile const uint32_t*)(clock_of(S, b) + b), u = k + 1;
  for (;; ++u) {
    if (u > last) {                                    // fences that came meanwhile: their releases may have read a record before this row
      __threadfence();
      last = *(volatile const uint32_t*)(clock_of(S, b) + b);
      if (u > last) break;
    }
    uint32_t* q = relcov_of(S, b, u);
    if (*(volatile const uint32_t*)(q + 32) == u + 1) take(q, r);
  }
  __threadfence();
  bool finished = false;
  for (uint32_t j = 1; j < WO_RELH && j <= k && !finished; ++j) {
    const uint32_t* q = relcov_of(S, b, k - j);
    const uint32_t tag = *(volatile const uint32_t*)(q + 32);
    if (!tag) continue;
    // A lower tag (this value has no release): what an earlier value left there, which this one covers too.
    // A higher tag: the value 64 later has the slot by now, with what it held and what came too late for it. Taking that
    // can cover too much, which hides a race at worst.
    finished = tag == k - j + 1 && *(volatile const uint32_t*)(q + 33) == 0;   // read before the record itself
    __threadfence();
    take(c, q);
  }
  __threadfence();
  atomicAdd(c + 33, 0xFFFFFFFFu);
}

// Join src into dst entrywise, by the lanes in `lanes` working together (each takes every 32nd entry).
// own: an entry to take as v_own instead of what src holds.
__device__ void join(const DevState* S, uint32_t* dst, const uint32_t* src, unsigned lanes, uint32_t own = 0xFFFFFFFFu, uint32_t v_own = 0) {
  const uint32_t lane = get_laneid(), rank = __popc(lanes & ((1u << lane) - 1)), width = __popc(lanes);
  for (uint32_t i = rank; i < S->n; i += width) { const uint32_t v = i == own ? v_own : *(volatile const uint32_t*)(src + i); if (v) atomicMax(dst + i, v); }
}
// Join a location's clock src into dst, and into the warp row wdst when there is one, eight entries at a time; each group
// is applied only if the location's version is still ver after the group was read. A release makes the version odd before
// it writes an entry (and fences in between), so a group read with the version unchanged came from the clock of version
// ver. Returns false, having applied only entries of that clock, once a release has begun.
__device__ bool join_stable(const DevState* S, uint32_t* dst, uint32_t* wdst, const uint32_t* src, const SyncEntry* e,
                            uint32_t ver) {
  constexpr uint32_t G = 8;
  for (uint32_t i0 = 0; i0 < S->n; i0 += G) {
    uint32_t v[G];
    for (uint32_t j = 0; j < G; ++j) v[j] = i0 + j < S->n ? *(volatile const uint32_t*)(src + i0 + j) : 0u;
    __threadfence();
    if (e->version != ver) return false;
    for (uint32_t j = 0; j < G; ++j)
      if (v[j]) { atomicMax(dst + i0 + j, v[j]); if (wdst) atomicMax(wdst + i0 + j, v[j]); }
  }
  return true;
}

__device__ __forceinline__ void prof(DevState* S, uint32_t slot, unsigned long long v = 1) { if (S->prof) atomicAdd(S->prof + slot, v); }

__device__ __forceinline__ uint32_t slot_hash(unsigned long long key, uint32_t bits);

// True the first time this (earlier instruction, later instruction, kind) is seen: only then is a record stored. The
// record buffer used to fill with the first few pairs' repeats (Hazy: 26M records for 7 pairs), so a pair that first
// raced later was never printed, among them Hazy's up/gate -> down-projection handoff (Megakernels#15).
__device__ bool first_of_pair(DevState* S, uint32_t a, uint32_t b, uint32_t kind, uint32_t space) {
  const unsigned long long key = (((unsigned long long)a << 32) | ((unsigned long long)b << 4) | (kind << 1) | space) + 1;
  const uint32_t mask = (1u << PAIR_BITS) - 1;
  for (uint32_t p = 0, i = slot_hash(key, PAIR_BITS); p < 64; ++p, i = (i + 1) & mask) {
    const unsigned long long k = *(volatile unsigned long long*)(S->pairs + i);
    if (k == key) return false;
    if (k == 0) { const unsigned long long old = atomicCAS(S->pairs + i, 0ull, key); if (old == 0) return true; if (old == key) return false; }
  }
  return true;   // table full: store it anyway
}

__device__ void report(DevState* S, uint64_t addr, uint32_t iid_prev, uint32_t iid_cur, unsigned long long prev,
                       unsigned long long cur, uint32_t kind) {
  const uint32_t pb = p_block(prev);
  if (pb == p_block(cur) && pb < S->nb && (*(volatile uint32_t*)(S->flag_over + pb) & 1u)) { atomicAdd(S->n_flag_over, 1u); return; }
  if (!first_of_pair(S, iid_prev, iid_cur, kind, 0)) return;
  const unsigned int i = atomicAdd(S->n_records, 1u);
  if (i >= MAX_RECORDS) return;
  RaceRecord& r = S->records[i];
  r.addr = addr; r.iid_prev = iid_prev; r.iid_cur = iid_cur; r.warp_prev = p_warp(prev); r.warp_cur = p_warp(cur); r.kind = kind;
  r.space = 0;
  __threadfence_system();
  r.ready = 1;
}

__device__ __forceinline__ uint32_t slot_hash(unsigned long long key, uint32_t bits) { return (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - bits)); }

__device__ ShadowEntry* shadow_of(DevState* S, uint64_t word) {
  const unsigned long long key = word + 1; const uint32_t mask = (1u << S->shadow_bits) - 1;
  uint32_t idx = slot_hash(key, S->shadow_bits);
  for (uint32_t p = 0; p < PROBE; ++p, idx = (idx + 1) & mask) {
    ShadowEntry* e = S->shadow + idx;
    const unsigned long long k = *(volatile unsigned long long*)&e->key;
    if (k == key) return e;
    if (k == 0) { const unsigned long long old = atomicCAS(&e->key, 0ull, key); if (old == 0 || old == key) return e; }
  }
  atomicAdd(S->n_dropped, 1u);
  return nullptr;
}

// A wait for another callback. The CPU replay decides what it means (tests/replay_cuda.h); on the device it is empty.
#ifndef SYNCSAN_CPU_REPLAY
__device__ __forceinline__ void replay_spin(const void*) {}
#endif

// A release/acquire location's entry, created on first use with a zeroed clock (create = false: only look it up). When
// the clock pool is full the entry is marked NO_SLOT and the location isn't tracked; it never blocks a later lookup.
__device__ SyncEntry* sync_entry(DevState* S, uint64_t word, bool create) {
  const unsigned long long key = word + 1; const uint32_t mask = (1u << SYNC_BITS) - 1;
  uint32_t idx = slot_hash(key, SYNC_BITS);
  for (uint32_t p = 0; p < PROBE; ++p, idx = (idx + 1) & mask) {
    SyncEntry* e = S->sync + idx;
    unsigned long long k = *(volatile unsigned long long*)&e->key;
    if (k == 0 && create) {
      const unsigned long long old = atomicCAS(&e->key, 0ull, key);
      if (old == 0) {   // we own the entry: give it a zeroed clock, or mark it untracked
        const unsigned int s = atomicAdd(S->pool_used, 2u);   // the clock now and the clock before the last release
        if ((uint64_t)(s + 2) * S->n > S->pool_words) { atomicAdd(S->n_sync_dropped, 1u); e->slot = NO_SLOT; }
        else { uint32_t* c = S->pool + (size_t)s * S->n; for (uint32_t i = 0; i < 2 * S->n; ++i) c[i] = 0; e->slot = s; }
        __threadfence(); e->ready = 1;
        return e;
      }
      k = old;
    }
    if (k == key) { while (!e->ready) replay_spin(e); return e; }
    if (k == 0) return nullptr;
  }
  if (create) atomicAdd(S->n_sync_dropped, 1u);
  return nullptr;
}

__device__ __forceinline__ uint32_t* clock_at(const DevState* S, const SyncEntry* e) {
  return (!e || e->slot == NO_SLOT) ? nullptr : S->pool + (size_t)e->slot * S->n;
}

// Same block: another warp's access is ordered only by a barrier in between (a different epoch). Another block: by an
// edge that brought its clock into this block's row.
__device__ __forceinline__ bool ordered(const DevState* S, unsigned long long prev, uint32_t prev_s, uint32_t block, uint32_t wib,
                                        uint32_t epoch) {
  const uint32_t pb = p_block(prev);
  if (pb == block) {
    if (p_wib(prev) == wib) return true;
    // warps of one block: by the shared clocks (full and named barriers, mbarriers) when they are on, else barrier epochs
    // (also in launches too large for warp-level ordering between blocks: by epochs alone, every handoff through a flag
    // between two warps of one block was reported there)
    if (S->sm_vc && block < S->nb && prev_s)
      return *(volatile const uint32_t*)(sm_row(S, block, wib) + p_wib(prev)) >= prev_s ||
             (!S->wo && S->returned && *(volatile const uint32_t*)(S->returned + block) >= p_clock(prev));   // see `returned`
    return p_epoch(prev) != (epoch & EPOCH_MASK);
  }
  // A copy (block = an agent slot, wib/epoch = the issuing warp's) against an earlier access by its own block: ordered after
  // it as the issuing warp is, by program order or a barrier in between.
  if (block >= S->nb && pb == block - S->nb) return p_wib(prev) == wib || p_epoch(prev) != (epoch & EPOCH_MASK);
  if (pb == S->nb + block && block < S->nb &&           // this block's copy agent: this warp may have waited on it itself
      *(volatile const uint32_t*)(S->warp_agent + block * 32 + wib) >= p_clock(prev)) return true;
  if (S->wo && block < S->nb && pb < S->nb && prev_s) {
    // this warp must have acquired a release of pb at or after the access, and that release must cover the accessing warp
    const uint32_t v = *(volatile const uint32_t*)(wrow_of(S, block, wib) + pb);
    if (v < p_clock(prev)) return false;
    const uint32_t* c = relcov_of(S, pb, v);
    if (*(volatile const uint32_t*)(c + 32) == v + 1 && *(volatile const uint32_t*)(c + p_wib(prev)) < prev_s) return false;
    return true;
  }
  return (*(volatile const uint32_t*)(clock_of(S, block) + pb) & CLOCK_MASK) >= p_clock(prev);
}

__device__ void sm_bar_acquire(DevState* S, uint32_t id);
// SYNCSAN_FLAGDBG & 64 in a -DSYNCSAN_DEBUG build: print why a reported global pair was not ordered
#ifdef SYNCSAN_DEBUG
__device__ void why_unordered(const DevState* S, unsigned long long prev, uint32_t prev_s, uint32_t block, uint32_t wib, uint32_t epoch) {
  const uint32_t pb = p_block(prev);
  if (pb == block) { printf("syncsan-dbg: same block %u: prev warp %u s=%u, my row[%u]=%u wo=%u\n", block, p_wib(prev), prev_s, p_wib(prev),
                             S->sm_vc ? *(volatile const uint32_t*)(sm_row(S, block, wib) + p_wib(prev)) : 0, S->wo); return; }
  if (S->wo && block < S->nb && pb < S->nb && prev_s) {
    const uint32_t v = *(volatile const uint32_t*)(wrow_of(S, block, wib) + pb);
    const uint32_t* c = relcov_of(S, pb, v);
    printf("syncsan-dbg: prev b%u w%u clock %u s=%u; me b%u w%u: wrow[pb]=%u blockclock[pb]=%u; relcov(v) tag=%u (want %u) cov[w]=%u\n",
           pb, p_wib(prev), p_clock(prev), prev_s, block, wib, v, *(volatile const uint32_t*)(clock_of(S, block) + pb) & CLOCK_MASK,
           *(volatile const uint32_t*)(c + 32), v + 1, *(volatile const uint32_t*)(c + p_wib(prev)));
    return;
  }
  printf("syncsan-dbg: prev b%u clock %u s=%u; me b%u: blockclock[pb]=%u (wo %u)\n", pb, p_clock(prev), prev_s, block,
         *(volatile const uint32_t*)(clock_of(S, block) + pb) & CLOCK_MASK, S->wo);
}
#else
__device__ __forceinline__ void why_unordered(const DevState*, unsigned long long, uint32_t, uint32_t, uint32_t, uint32_t) {}
#endif
__device__ void flag_release(DevState* S, uint32_t b, uint32_t w, uint32_t key, uint32_t at);
__device__ uint32_t* flag_find(const DevState* S, uint32_t b, uint32_t key, bool create, uint32_t* slot);
__device__ void flag_acquire(DevState* S, uint32_t b, uint32_t w, uint32_t key, uint32_t fv = FLAG_UNSURE);
__device__ void flag_write(DevState* S, uint32_t t, uint32_t b, uint32_t w, uint32_t key, bool atomic, bool release, uint32_t at);
__device__ bool flag_room(const DevState* S, uint32_t b, uint32_t key);
// The fence a strong write of thread t releases to its block's warps: 1 + its warp's clock at the fence, 0 for none. used: an
// earlier write has released it. From then on it stands for what the warp had done by that first release.
__device__ uint32_t fence_of(DevState* S, uint32_t t, uint32_t b, uint32_t w, bool& used) {
  const uint32_t f = S->wfenced[t];
  if (!f) return 0;
  used = f != 0xFFFFFFFFu && (f & FENCE_USED);
  if (used) return f & ~FENCE_USED;
  S->wfenced[t] = (f == 0xFFFFFFFFu ? own_s(S, b, w) + 1 : f) | FENCE_USED;
  return f;
}
__device__ uint32_t flag_version(const DevState* S, uint32_t b, uint32_t key);
__device__ void flag_acquire_slot(DevState* S, uint32_t b, uint32_t w, uint32_t slot);
// A flag's key in its block's table: a shared location by its offset (below 2^24), a global one by a hash of its word.
__device__ __forceinline__ uint32_t gkey(uint64_t addr) { return 0x80000000u | (uint32_t)(((addr >> 2) * 0x9E3779B97F4A7C15ull) >> 33); }

// Experimental load-time join for known relaxed shared reads. Accumulate
// componentwise maxima in a lane-private row, not in the warp's live clock.
// Each participating lane reserves once per launch from the same n-word
// pool as sync_entry. n >= 2. Never spin, alias or silently fall back to
// the fence-time clock if the pool fills. Like the rest of the detector,
// this observes the pre-access callback, not the actual reads-from edge.
__device__ void snapshot_poll(DevState* S, uint32_t t, uint32_t slot) {
  if (S->flag_dbg & 4) return;
  uint64_t& state = S->pending_shared[t];
  if (state == NO_SLOT) return;
  const uint32_t words = SM_SLOTS + (S->wo ? S->n : 0);
  if (!state) {
    const uint32_t rows = (words + S->n - 1) / S->n;
    const uint32_t start = atomicAdd(S->pool_used, rows);
    if (((uint64_t)start + rows) * S->n > S->pool_words) {
      state = NO_SLOT;
      atomicAdd(S->n_sync_dropped, 1u);
      return;
    }
    state = start + 1;
  }
  uint32_t* snap = S->pool + (size_t)((uint32_t)state - 1) * S->n;
  const bool live = state & SNAPSHOT_LIVE;
  const uint32_t* local = S->sm_mbar + (size_t)slot * SM_SLOTS;
  for (uint32_t i = 0; i < words; ++i) {
    const uint32_t v = i < SM_SLOTS ? *(volatile const uint32_t*)(local + i)
        : *(volatile const uint32_t*)(S->wmbar + (size_t)slot * S->n + i - SM_SLOTS);
    if (!live || snap[i] < v) snap[i] = v;
  }
  state |= SNAPSHOT_LIVE;
}

__device__ void snapshot_fence(DevState* S, uint32_t t, uint32_t b, uint32_t w) {
  uint64_t& state = S->pending_shared[t];
  if (!(state & SNAPSHOT_LIVE)) return;
  state &= ~SNAPSHOT_LIVE;
  const uint32_t* snap = S->pool + (size_t)((uint32_t)state - 1) * S->n;
  uint32_t* row = sm_row(S, b, w);
  for (uint32_t i = 0; i < SM_SLOTS; ++i) if (snap[i]) atomicMax(row + i, snap[i]);
  if (S->wo) join1(S, wrow_of(S, b, w), snap + SM_SLOTS);
}

// After BAR.SYNC / BAR.RED id: the warp has passed one more barrier (global memory: epochs), and has seen what every
// participant released into the barrier's clock before it (shared memory).
extern "C" __device__ __noinline__ void syncsan_bar_post(int pred, uint32_t id, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (!pred) return;
  const unsigned lanes = __activemask();
  if (get_laneid() == (unsigned)(__ffs(lanes) - 1)) {
    prof(S, PROF_BAR); atomicAdd(S->epoch + my_warp(S), 1u);
    sm_bar_acquire(S, id);
  }
  __syncwarp(lanes);
}

// After FENCE.VIEW.ASYNC.S (fence.proxy.async for shared memory): the block's count of proxy fences ticks.
extern "C" __device__ __noinline__ void syncsan_proxy_fence(int pred, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (!pred || !S->sm_pf) return;
  if (get_laneid() == (unsigned)(__ffs(__activemask()) - 1)) atomicAdd(S->sm_pf + linear_cta(S), 1u);
}

// The thread's last synchronizing load has run by now: settle what it can have seen. Its check ran before it, and other
// warps may have released in between (a T4 run reported cuOpt's and prism-q's fixed versions for that, Dec 24).
//   a .gpu load or RMW: the location's release count, after which a release can't be the one it read, and the write it observed, are taken here;
//   a .cta or shared load: it acquires what a warp of its block has released through the location by now.
// Each errs to the later release, so a pair can be missed in that window but not invented. An RMW that returns a value too is
// credited with the last write recorded by the time it has run: the last block to arrive at a counter may reset it with a
// plain store, and an arrival checked after its own but run before it was reported (ptx-puzzles 7's correct barrier). One
// that returns nothing (RED) is not: its thread cannot know it was the last, so a plain access that counts on it needs other
// ordering (cuOpt's score pair, which crediting it hid).
constexpr unsigned long long OPEN_PENDING = 1ull << 63, OPEN_CTA = 1ull << 62, OPEN_SHARED = 1ull << 61, OPEN_OBS = 1ull << 60, OPEN_WRITE = 1ull << 59, OPEN_ADDR = (1ull << 56) - 1;
__device__ void keep_fence_view(DevState* S);
__device__ __noinline__ void settle_open(DevState* S, unsigned mask) {
  const uint32_t t = my_thread(S);
  const unsigned long long o = S->open_load[t];
  if (__ballot_sync(mask, (o & (OPEN_SHARED | OPEN_CTA)) != 0)) keep_fence_view(S);
  if (o) {
    S->open_load[t] = 0;
    const uint64_t a = o & OPEN_ADDR;
    if (o & OPEN_WRITE) { atomicAdd(S->flag_busy + (S->flag_mine[t] - 1), 0xFFFFFFFFu); S->flag_mine[t] = 0; }   // its write has run
    if (o & OPEN_SHARED) flag_acquire(S, linear_cta(S), linear_tid() >> 5, (uint32_t)a);
    if (o & OPEN_CTA) flag_acquire(S, linear_cta(S), linear_tid() >> 5, gkey(a), S->flag_cur ? S->open_fv[t] : FLAG_UNSURE);
    if (o & OPEN_PENDING) {
      const unsigned long long w = (a >> 2) + 1;
      const uint32_t n = S->pending_n[t] & PN_MASK, live = n < PENDING ? n : PENDING;
      for (uint32_t k = 0; k < live; ++k) {
        const size_t i = (size_t)t * PENDING + k;
        if (S->pending[i] != w) continue;
        // the location's releases by now: one that begins later stores after this load has run. One copying its clocks at
        // this moment (odd) has not stored yet either.
        const SyncEntry* se = S->acq_slack ? sync_entry(S, a >> 2, false) : nullptr;
        const uint32_t ver = (se && se->slot != NO_SLOT) ? se->version & ~1u : 0u;
        S->pending_vt[i] = (ver << 16) | (S->pending_vt[i] & 0xFFFFu);
        if ((o & OPEN_OBS) && S->pending_obs) if (const ShadowEntry* e = shadow_of(S, a >> 2)) S->pending_obs[i] = *(volatile const unsigned long long*)&e->writer;
      }
    }
  }
  __syncwarp(mask);   // a warp's lanes share its acquired clocks: none goes on to its own check before all have settled
}
// Before this warp learns something from an acquire or a barrier: if one of its threads has a fence that may still make a later store a
// release, keep what the warp had seen at that fence, once per fence (the first acquire after it finds the rows as they were).
__device__ void keep_fence_view(DevState* S) {
  if (!S->wo || !S->snap || !S->sm_vc) return;
  const unsigned lanes = __activemask(), with = __ballot_sync(lanes, (S->fenced[my_thread(S)] | S->wfenced[my_thread(S)]) != 0);
  if (!with) return;
  if ((int)get_laneid() == __ffs(with) - 1) {
    const uint32_t b = linear_cta(S), w = linear_tid() >> 5, t = my_thread(S);
    uint32_t* z = snap_of(S, b, w);
    const uint32_t k = S->fenced[t] & ~FENCE_USED, a = S->wfenced[t] & ~FENCE_USED;
    if (z[0] != k || z[1] != a) {
      z[0] = z[1] = 0;   // not usable while it changes
      const uint32_t* r = sm_row(S, b, w); const uint32_t* o = wrow_of(S, b, w);
      for (uint32_t i = 0; i < SM_SLOTS; ++i) z[SNAP_HEAD + i] = *(volatile const uint32_t*)(r + i);
      for (uint32_t i = 0; i < S->n; ++i) z[SNAP_HEAD + SM_SLOTS + i] = *(volatile const uint32_t*)(o + i);
      z[1] = a; z[0] = k;
    }
  }
  __syncwarp(lanes);
}
__device__ __forceinline__ void settle_load(DevState* S) {
  const unsigned mask = __activemask();
  if (__ballot_sync(mask, S->open_load[my_thread(S)] != 0)) settle_open(S, mask);
}

// Before EXIT: the thread's last write has run, so it no longer counts as in flight.
extern "C" __device__ __noinline__ void syncsan_exit(int pred, uint64_t pstate) {
  if (pred) settle_load((DevState*)pstate);
}

// The acquire of a read that saw another block's plain store (foreign_store): what warps of this block had released to that block comes back
// through the store's clock, whose entry for this block names the last release it holds and so the coverage record. False when
// the location has been released again since the read's check, or the record is gone: then the flag clock decides, as before.
__device__ bool foreign_acquire(DevState* S, const SyncEntry* e, const uint32_t* c, uint32_t vt, uint32_t b, uint32_t w) {
  if (!c || (vt >> 16) != (vt & 0xFFFFu)) return false;
  const uint32_t ver = e->version;
  if ((ver & 0xFFFFu) != (vt & 0xFFFFu)) return false;
  __threadfence();
  const bool plain = (*(volatile const unsigned long long*)&e->rel_tag & REL_PLAIN) != 0;
  const uint32_t v = *(volatile const uint32_t*)(c + b);
  uint32_t cov[32];
  if (v) {
    const uint32_t* q = relcov_of(S, b, v);
    if (*(volatile const uint32_t*)(q + 32) != v + 1 || *(volatile const uint32_t*)(q + 33)) return false;
    __threadfence();
    for (uint32_t i = 0; i < 32; ++i) cov[i] = *(volatile const uint32_t*)(q + i);
    __threadfence();
    if (*(volatile const uint32_t*)(q + 32) != v + 1) return false;
  }
  __threadfence();
  if (!plain || e->version != ver) return false;
  if (v) { uint32_t* row = sm_row(S, b, w); for (uint32_t i = 0; i < 32; ++i) if (cov[i]) atomicMax(row + i, cov[i]); }
  return true;
}

// Warp w of block b takes over what the latest release of its own block that it has acquired covers. A record holds what it held for the value
// 64 before, so one that a later release has taken since covers this one too.
__device__ void own_return(const DevState* S, uint32_t b, uint32_t w) {
  const uint32_t v = *(volatile const uint32_t*)(wrow_of(S, b, w) + b);
  const uint32_t* q = relcov_of(S, b, v);
  if (!v || *(volatile const uint32_t*)(q + 32) < v + 1) return;
  __threadfence();
  uint32_t* row = sm_row(S, b, w);
  for (uint32_t i = 0; i < 32; ++i) { const uint32_t c = *(volatile const uint32_t*)(q + i); if (c) atomicMax(row + i, c); }
}

extern "C" __device__ __noinline__ void syncsan_fence(int pred, uint32_t kind, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (kind & FENCE_NEG_GUARD) { pred = !pred; kind &= ~FENCE_NEG_GUARD; }
  // A release's own MEMBAR (st.release, atom.release): it orders what came before for the write that follows and acquires
  // nothing, unlike a fence, whose MEMBAR is followed by CCTL.IVALL. Loads before it stay pending for a later fence.
  const bool release_only = kind & FENCE_RELEASE;
  kind &= ~FENCE_RELEASE;
  settle_load(S);
  if (!pred) return;
  const uint32_t t = my_thread(S);
  if (kind != FENCE_CCTL && S->sm_vc && S->flags_on) {
    // Among the warps of the block (flag clocks): the thread's next strong stores or atomics, or its next shared store, release what
    // the warp did before this fence. The warp's clock ticks here (SYNCSAN_FLAGDBG bit 8, on by default since Dec 26), so what it
    // does between the fence and the store is not taken as released. Without the bit it is, which can hide a race.
    const unsigned lanes = __activemask();
    const int lead = __ffs(lanes) - 1;
    const uint32_t b = linear_cta(S), w = linear_tid() >> 5;
    uint32_t v = 0;
    if ((int)get_laneid() == lead) v = (S->flag_dbg & 8) ? atomicAdd(sm_row(S, b, w) + w, 1u) : 0xFFFFFFFEu;
    v = __shfl_sync(lanes, v, lead);
    (release_only ? S->fence_once[2 * t + 1] : S->wfenced[t]) = v + 1;
    if (S->pending_shared && (S->flag_dbg & FLAG_SNAPSHOT)) {
      snapshot_fence(S, t, b, w);
    } else if (S->pending_shared) {
      uint64_t pending = take_shared_flags(S->pending_shared[t], kind);
      while (pending) {
        const uint32_t bit = __ffsll(pending) - 1;
        flag_acquire_slot(S, b, w, b * SM_TAB + SM_MBARS + bit);
        pending &= pending - 1;
      }
    }
  }
  if (kind == FENCE_CTA) {   // nothing between blocks; strong loads before it acquire for this block's warps only, and stay
                             // pending: a .gpu fence after this one makes them acquire between blocks 
    const uint32_t np = S->pending_n[t] & PN_MASK;
    if (np) {
      for (uint32_t k = 0; k < (np < PENDING ? np : PENDING); ++k)
        flag_acquire(S, linear_cta(S), linear_tid() >> 5, gkey((S->pending[(size_t)t * PENDING + k] - 1) << 2), S->flag_cur && S->pending_fv[(size_t)t * PENDING + k] != FLAG_FOREIGN ? S->pending_fv[(size_t)t * PENDING + k] : FLAG_UNSURE);
    }
    return;
  }
  if (kind != FENCE_CCTL) {
    // The thread's next strong store or atomic is a release of what came before this fence: the block clock ticks here,
    // and the release publishes the value it had at the fence, so accesses between the fence and the store (stamped
    // with the newer value) are not published by it (a fence, then a critical section, then the unlocking store).
    const uint32_t b = linear_cta(S), v = S->warp_agent[my_warp(S)];
    // what this warp's waits saw of the block's copy agent goes into the block's clock, so a release carries it
    if (v && S->n > S->nb) atomicMax(clock_of(S, b) + S->nb + b, v);
  }
  if (kind == FENCE_SC) {                               // SC fences synchronize in their total order: join the SC clock, then publish
    const unsigned lanes = __activemask();
    if (get_laneid() == (unsigned)(__ffs(lanes) - 1)) { prof(S, PROF_SC); prof(S, PROF_JOIN_ENTRIES, 2ull * S->n); }
    const uint32_t b = linear_cta(S), wib = linear_tid() >> 5;
    uint32_t* mine = clock_of(S, b);
    join(S, mine, S->sc_clock, lanes);
    if (S->wo) join(S, wrow_of(S, b, wib), S->sc_clock, lanes);
    __syncwarp(lanes);
    // Publish the block's clock as it was when this warp's coverage was recorded, not as it is by the join: another warp's fence
    // may have ticked it meanwhile, and that value's record is not written yet (or not by a release at all).
    uint32_t k = 0;
    if (get_laneid() == (unsigned)(__ffs(lanes) - 1)) { k = *(volatile uint32_t*)(mine + b); if (S->wo) rel_cover(S, b, wib, k, fence_clock(S->wfenced[t])); }
    k = __shfl_sync(lanes, k, __ffs(lanes) - 1);
    join(S, S->sc_clock, mine, lanes, b, k);
    __threadfence();
    __syncwarp(lanes);
  }
  if (kind != FENCE_CCTL) {   // after the SC publish, so both it and the thread's next release carry the fence-time value
    const uint32_t b = linear_cta(S);
    const unsigned lanes = __activemask();
    const int lead = __ffs(lanes) - 1;
    uint32_t k = 0;
    if ((int)get_laneid() == lead) k = atomicAdd(clock_of(S, b) + b, 1u);
    k = __shfl_sync(lanes, k, lead);
    (release_only ? S->fence_once[2 * t] : S->fenced[t]) = k + 1;
#ifdef SYNCSAN_DEBUG
    if (S->flag_dbg & 32) printf("syncsan-dbg: fence kind %u block %u thread %u -> fenced %u\n", kind, b, linear_tid(), k + 1);
#endif
  }
  if (kind == FENCE_CCTL && __ballot_sync(__activemask(), (S->pending_n[t] & PN_MASK) != 0)) keep_fence_view(S);
  const uint32_t np = release_only ? 0u : S->pending_n[t] & PN_MASK;
  if (np) {                                             // strong loads before this fence: each was an acquire
    // none is pending now, but what each observed stays known (own_obs in check_access)
    const uint32_t kept = S->pending_n[t] >> 16, live = np < PENDING ? np : PENDING;
    S->pending_n[t] = (kept > live ? kept : live) << 16;
    uint32_t* mine = clock_of(S, linear_cta(S));
    for (uint32_t k = 0; k < (np < PENDING ? np : PENDING); ++k) {
      const unsigned long long pw = S->pending[(size_t)t * PENDING + k];
      const uint32_t fv = S->flag_cur ? S->pending_fv[(size_t)t * PENDING + k] : FLAG_UNSURE;
      SyncEntry* e = sync_entry(S, pw - 1, false);
      const uint32_t* c = clock_at(S, e);
      // a release by a warp of this block, unless another block's store has replaced it (fence.sc also orders by itself: left alone)
      if (fv != FLAG_FOREIGN || kind == FENCE_SC || !foreign_acquire(S, e, c, S->pending_vt[(size_t)t * PENDING + k], linear_cta(S), linear_tid() >> 5))
        flag_acquire(S, linear_cta(S), linear_tid() >> 5, gkey((pw - 1) << 2), fv == FLAG_FOREIGN ? FLAG_UNSURE : fv);
      if (!c) continue;
      // The acquire synchronizes with the release whose write the load read, not with whatever the location holds now
      // (Haining Tong's review): a release that landed between the load and this fence is not acquired. syncsan doesn't
      // see the value the load returned, only the location's version when its check ran just before the load, and again
      // when the thread was next seen after it (settle_load); a release makes the version odd, copies its clocks and makes
      // it even again, all before its store. So:
      //   no release since the check: the clock as it is now, exactly;
      //   the last release began after the load was settled: the load can't have read it, and the fence
      //   joins the clock from before it (the location keeps one previous clock; with two or more later releases that is
      //   the latest the load could have read);
      //   otherwise the load may have read either, and a plain store's release replaces the clock: the fence joins both.
      // A release may be copying the clocks while the join reads them, so the join starts only on an even version and
      // applies only entries read while the version stayed the same (join_stable). When a release began meanwhile it
      // decides again and joins again: what it applied came from the clock it chose then, and the second join adds the
      // clock it chooses now. After eight tries it reads through; PROF_ACQ_RETRY counts the repeats.
      const uint32_t vt = S->pending_vt[(size_t)t * PENDING + k];
      uint32_t src_ver = 0;
      bool skip = false;
      for (uint32_t tries = 0;; ++tries) {
        const uint32_t ver = e->version;
        if (ver & 1u) { replay_spin((const void*)&e->version); continue; }   // a release is copying its clock: wait
        __threadfence();
        const uint32_t* src = c; src_ver = ver;
        const uint32_t* also = nullptr;
        if (((ver - vt) & 0xFFFFu) != 0u) {
          if (S->acq_slack && ((ver ^ (vt >> 16)) & 0xFFFFu) != 0u) {
            src = c + S->n; src_ver = e->prev_ver;   // the clock as of the version before that release
          } else also = c + S->n;
        }
        if (!also && S->joined_slot[t] == e->slot + 1 && S->joined_ver[t] == src_ver) { prof(S, PROF_ACQ_SKIP); skip = true; break; }   // spin-polling: nothing new to join
        prof(S, PROF_ACQ_JOIN); prof(S, PROF_JOIN_ENTRIES, S->n);
        // the warp's own row gets what this warp itself has acquired
        uint32_t* row = S->wo ? wrow_of(S, linear_cta(S), linear_tid() >> 5) : nullptr;
        if ((!also || join_stable(S, mine, row, also, e, ver)) && join_stable(S, mine, row, src, e, ver)) break;
        if (tries >= 7) {
          // Under a stream of releases (every block arriving at one grid barrier) no copy may ever finish undisturbed, and
          // keeping a partial one reported correct grid.sync() code. The clocks of atomic releases only grow, so both slots
          // read straight through hold at least what the load saw, and perhaps more, which can hide a race at worst. (A
          // stream of plain stores replaces them; that many between one load and its fence is not a pattern we know.)
          join1(S, mine, c); join1(S, mine, c + S->n);
          if (row) { join1(S, row, c); join1(S, row, c + S->n); }
          break;
        }
        prof(S, PROF_ACQ_RETRY);
      }
      if (!skip) { S->joined_slot[t] = e->slot + 1; S->joined_ver[t] = src_ver; }
      // A handoff between two warps of this block through another one (x by warp 0, a flag to block 1, its flag to warp 1): the clock just
      // joined holds this block's own release, and warps of one block are ordered by their shared clocks alone, which knew
      // nothing of it: correct code was reported every time (Dec 31). The release's coverage says how far each warp got.
      // Only from another block's release: coverage is cumulative, and for this block's own the flag clock is exact.
      if (!S->wo && !skip && S->returned) {   // no coverage records in large launches: up to that release, for the whole block
        const uint32_t b = linear_cta(S), from = (uint32_t)((*(volatile const unsigned long long*)&e->rel_tag & ~REL_PLAIN) >> 32) - 1;
        const uint32_t v = from != b ? *(volatile const uint32_t*)(c + b) : 0u;
        if (v) atomicMax(S->returned + b, v);
      }
      if (S->wo && !skip) {
        const uint32_t b = linear_cta(S), from = (uint32_t)((*(volatile const unsigned long long*)&e->rel_tag & ~REL_PLAIN) >> 32) - 1;
        if (from != b) own_return(S, b, linear_tid() >> 5);
      }
    }
  }
}

__device__ void shadow_check(DevState* S, uint32_t iid, bool write, bool sync, uint32_t size, uint64_t addr, uint32_t block,
                             uint32_t wib, uint32_t epoch, uint32_t clock, uint32_t s = 0, unsigned long long own_obs = 0, bool cta = false, bool nc = false);
__device__ void sm_access(DevState* S, uint32_t iid, uint32_t flags, uint32_t size, uint32_t off);

// Another block's plain store ends the release chain a warp of this block began at the location: a later acquire here synchronizes with
// that store alone. The block's flag clock knows nothing of it, and credited the acquire with the older release too (a lock
// handed from one warp to another of its block through a third block that acquired nothing). Is that certainly the write a strong
// read about to run will see? The location's last release is a plain store by another block, and it has run. In any doubt the answer
// is no and the flag clock is used as before, which can only hide a race.
__device__ bool foreign_store(const DevState* S, const SyncEntry* e, uint32_t block, uint32_t key) {
  if (!S->wo || !e || e->slot == NO_SLOT) return false;
  const uint32_t v = e->version;
  if (v & 1u) return false;
  __threadfence();
  const unsigned long long tag = *(volatile const unsigned long long*)&e->rel_tag;
  const uint32_t fb = (uint32_t)((tag & ~REL_PLAIN) >> 32) - 1;
  if (!(tag & REL_PLAIN) || fb == block || fb >= S->nb || flag_version(S, fb, key) == FLAG_UNSURE) return false;
  __threadfence();
  return e->version == v && *(volatile const unsigned long long*)&e->rel_tag == tag;
}

__device__ __forceinline__ void check_access(DevState* S, uint32_t iid, uint32_t flags, uint32_t size, uint64_t addr) {
  settle_load(S);
  if ((flags & ACC_SHARED) || ((flags & ACC_GENERIC) && __isShared((const void*)addr))) {
    // a generic address in the shared window, or (LDS/STS through NVBit) already an offset into the block's shared memory
    const uint32_t off = __isShared((const void*)addr) ? (uint32_t)__cvta_generic_to_shared((const void*)addr) : (uint32_t)addr & 0xFFFFFFu;
    if (S->sm_shadow) sm_access(S, iid, flags, size, off);
    return;
  }
  if ((flags & ACC_GENERIC) && !__isGlobal((const void*)addr)) return;
  const uint32_t block = linear_cta(S), wib = linear_tid() >> 5, t = my_thread(S);
  uint32_t* mine = clock_of(S, block);
  const bool write = flags & ACC_WRITE, sync = flags & (ACC_STRONG | ACC_ATOMIC), cta = flags & ACC_CTA;
  const bool atomic = flags & ACC_ATOMIC, fclk = S->sm_vc && S->flags_on && S->flag_cur;
  uint32_t fv = fclk && sync && (!write || atomic) ? flag_version(S, block, gkey(addr)) : FLAG_UNSURE;   // before this access's own write
  if (fv != FLAG_UNSURE && !cta && S->acq_slack && foreign_store(S, sync_entry(S, addr >> 2, false), block, gkey(addr))) fv = FLAG_FOREIGN;
  const uint32_t wat = fence_clock(S->fence_once[2 * t] ? S->fence_once[2 * t + 1] : S->wfenced[t]);   // the warp's clock at the fence this write may release
  if (sync && write) {                                 // a release for the warps of this block (flag clock)
    bool used = false;
    uint32_t wf = S->fence_once[2 * t + 1];
    if (wf) S->fence_once[2 * t + 1] = 0;
    else { wf = fence_of(S, t, block, wib, used); if (used && !flag_room(S, block, gkey(addr))) wf = 0; }
    if (wf) flag_release(S, block, wib, gkey(addr), wf - 1);
    if (wf && cta) if (SyncEntry* e = sync_entry(S, addr >> 2, false)) atomicAnd((unsigned long long*)&e->rel_tag, ~REL_PLAIN);
    // PTX 8.9.4, release patterns: a release on a location followed by a strong write to it by the same thread is a release too. So a
    // relaxed store over this warp's own last strong write leaves the flag's clock as it is; over anyone else's it clears it.
    bool own = false;
    if (fclk && !wf && !atomic) if (const ShadowEntry* oe = shadow_of(S, addr >> 2)) {
      const unsigned long long w = *(volatile const unsigned long long*)&oe->writer;
      own = (w & VALID) && (w & F_SYNC) && p_block(w) == block && p_wib(w) == wib;
    }
    if (fclk && !own) flag_write(S, t, block, wib, gkey(addr), atomic, wf != 0, wf - 1);
  }
  // ld.acquire.cta compiles to a bare LDG.E.STRONG.CTA/.SM: a CTA-scoped strong read acquires what a warp of this block
  // released through the location (relaxed.cta compiles to the same instruction, so it is given the benefit of the doubt)
  if (sync && cta && (!write || (flags & ACC_ATOMIC))) { if (S->flag_cur) S->open_fv[t] = fv; S->open_load[t] = (S->open_load[t] & OPEN_WRITE) | OPEN_CTA | (addr & OPEN_ADDR); }
#ifdef SYNCSAN_DEBUG
  if ((S->flag_dbg & 32) && sync && write) printf("syncsan-dbg: strong write block %u thread %u fenced %u cta %d addr %llx\n", block, linear_tid(), S->fenced[t], (int)cta, (unsigned long long)addr);
#endif
  const uint32_t once = S->fence_once[2 * t], held = once ? once : S->fenced[t];
  if (sync && write && held && !cta) {                 // release: the location now carries this block's clock as of the fence
    // A write after the first one since the fence releases the same clock again, in another location. Its coverage is
    // recorded already, and it takes a new clock row only while there is plenty.
    const bool again = !once && (held & FENCE_USED);
    const uint32_t k = (held & ~FENCE_USED) - 1;       // the block's own entry when the fence ran
    if (once) S->fence_once[2 * t] = 0; else S->fenced[t] = held | FENCE_USED;
    // Lanes of this warp releasing the same location now: one of them updates its clocks for all, with the latest fence
    // value among them, so they don't take turns on the location's version (their clocks differ at most in that entry).
    const unsigned rpeers = __match_any_sync(__activemask(), addr);
    const bool first = __ballot_sync(rpeers, !again) != 0;
    const bool room = first || ((unsigned long long)*(volatile unsigned int*)S->pool_used * S->n < S->pool_words / 2 && *(volatile unsigned int*)S->pool_used < (1u << SYNC_BITS) / 2);
    SyncEntry* e = sync_entry(S, addr >> 2, room);
    uint32_t* c = clock_at(S, e);
    if (S->wo && !again) rel_cover(S, block, wib, k, wat);
    uint32_t kmax = k;
    for (unsigned m = rpeers; m; m &= m - 1) { const uint32_t o = __shfl_sync(rpeers, k, __ffs(m) - 1); if (o > kmax) kmax = o; }
    if (c && get_laneid() == (unsigned)(__ffs(rpeers) - 1) &&
        (first || (*(volatile unsigned long long*)&e->rel_tag & ~REL_PLAIN) != (((unsigned long long)(block + 1) << 32) | kmax))) {
      const uint32_t k = kmax;
      prof(S, PROF_REL); prof(S, PROF_JOIN_ENTRIES, S->n);
      // Release (Haining Tong's review): a plain strong store's release replaces the location's clock, while an atomic's
      // joins it, since a load that reads through a chain of RMWs synchronizes with every release in the chain. The
      // clock it had before is kept for an acquire whose load ran before this release (syncsan_fence).
      // The version is odd while the two clocks change: a concurrent release of this location waits, and an
      // acquiring fence waits, or rejoins if its join overlapped (syncsan_fence).
      uint32_t ver;
      for (;;) {
        ver = e->version;
        if (ver & 1u) { replay_spin((const void*)&e->version); continue; }   // another release of this location: wait
        if (atomicCAS((unsigned int*)&e->version, ver, ver + 1u) == ver) break;
      }
      __threadfence();
      // Lanes of a warp that store to the location after one fence but not together (diverged) are still one release for
      // the previous slot: it keeps the clock from before the warp's store, which a load that read the earlier value
      // acquires, rather than the clock the warp's previous lane left.
      const unsigned long long tag = ((unsigned long long)(block + 1) << 32) | k;
      const bool again = (e->rel_tag & ~REL_PLAIN) == tag;
      // what the warp had seen at the fence, when it has acquired something since (a fence before an acquire releases nothing of it)
      const uint32_t* z = S->wo && S->snap ? snap_of(S, block, wib) : nullptr;
      const uint32_t* seen = z && z[0] == k + 1 ? z + SNAP_HEAD + SM_SLOTS : nullptr;
      for (uint32_t i = 0; i < S->n; ++i) {
        const uint32_t v = i == block ? k : (seen && i != S->nb + block) ? seen[i] : mine[i];
        if (!again) c[S->n + i] = *(volatile uint32_t*)(c + i);
        if (flags & ACC_ATOMIC) { if (v) atomicMax(c + i, v); } else c[i] = v;
      }
      if (!again) e->prev_ver = ver;
      e->rel_tag = tag | (atomic ? 0ull : REL_PLAIN);
      __threadfence();
      atomicAdd((unsigned int*)&e->version, 1u);
      __threadfence();
    }
    if (!again) atomicAdd(mine + block, 1u);
  }
  if (sync && (!write || (flags & ACC_ATOMIC)) && !cta) {   // an acquire if a fence follows (a newer location replaces the oldest)
    // A location already pending isn't added again: a spin loop that polls an error flag on every pass would otherwise
    // push out the loads it actually waits on (Magni's admitter polls err_code while it waits on free-ring cells).
    const unsigned long long w = (addr >> 2) + 1;
    unsigned long long* pend = S->pending + (size_t)t * PENDING;
    const uint32_t kept = S->pending_n[t] & ~PN_MASK, n = S->pending_n[t] & PN_MASK, live = n < PENDING ? n : PENDING;
    // the location's version as this load's check runs, twice until settle_load knows the second (a later load of the word replaces them: it reads the same
    // write or a newer one), so the fence acquires the release this load read rather than one that came after it
    uint32_t at = n % PENDING;
    for (uint32_t k = 0; k < live; ++k) if (pend[k] == w) at = k + PENDING;
    const SyncEntry* se = S->acq_slack ? sync_entry(S, addr >> 2, false) : nullptr;
    const uint32_t ver = (se && se->slot != NO_SLOT) ? se->version & ~1u : 0u;
    S->pending_vt[(size_t)t * PENDING + at % PENDING] = (ver << 16) | (ver & 0xFFFFu);
    // The write a strong load observed: syncsan sees no values, so it takes the word's last recorded writer as the one
    // the load read. A later plain access by this thread is ordered after that write only (coherence through
    // observation), not after a strong write another thread makes later. For an RMW, whose
    // own write is the word's latest here, that is filled in once it has run (settle_open).
    unsigned long long seen = 0;
    if (!write) if (const ShadowEntry* oe = shadow_of(S, addr >> 2)) seen = *(volatile const unsigned long long*)&oe->writer;   // one 64-bit word
    if (S->pending_obs) S->pending_obs[(size_t)t * PENDING + at % PENDING] = seen;
    if (at < PENDING) { pend[at] = w; S->pending_n[t] = kept | (n + 1 < PN_MASK ? n + 1 : n + 1 - PENDING); }
    if (S->flag_cur) S->pending_fv[(size_t)t * PENDING + at % PENDING] = fv;
    S->open_load[t] = (S->open_load[t] & OPEN_WRITE) | OPEN_PENDING | (flags & ACC_NO_RESULT ? 0ull : OPEN_OBS) | (addr & OPEN_ADDR);
  }
  // Lanes of a warp touching the same address are ordered among themselves (one warp): one of them checks for all.
  const unsigned peers = __match_any_sync(__activemask(), addr);
  if (get_laneid() != (unsigned)(__ffs(peers) - 1)) return;
  const uint32_t epoch = *(volatile uint32_t*)(S->epoch + my_warp(S));
  // Coherence through observation (PTX 8.9.5, causality order's second clause): a thread that read this word with a strong
  // read or an atomic is ordered, on this word only, after the strong write it observed and the RMW chain before it, so a later
  // plain access to the word doesn't race with those writes. A fence in between changes nothing: the last block to take an
  // acq_rel ticket may set the count back with a plain store. The last PENDING words are remembered.
  unsigned long long own_obs = 0;   // the strong write this thread last observed on the word, if any
  if ((!sync || cta) && S->pending_obs) {   // a .cta access too: it is not morally strong with another block's write
    const unsigned long long w1 = (addr >> 2) + 1;
    const size_t base = (size_t)t * PENDING;
    const uint32_t pn = S->pending_n[t], n = pn & PN_MASK, live = n < PENDING ? n : PENDING, kept = pn >> 16;
    bool found = false;
    for (uint32_t k = 0; k < live; ++k) if (S->pending[base + k] == w1) { own_obs = S->pending_obs[base + k]; found = true; }
    for (uint32_t k = live; k < kept && !found; ++k) if (S->pending[base + k] == w1) { own_obs = S->pending_obs[base + k]; found = true; }
  }
  shadow_check(S, iid, write, sync, size, addr, block, wib, epoch, *(volatile uint32_t*)(mine + block), own_s(S, block, wib), own_obs, cta, (flags & ACC_NC) != 0);
}

// Check one access (by a warp, or by a block's copy agent with the issuing warp's wib and epoch) against the shadow of each word it covers,
// and leave it there.
__device__ __forceinline__ uint32_t wpage(uint64_t a) { return (uint32_t)((a >> 12) * 0x9E3779B1u) >> (32 - WPAGE_BITS); }
__device__ __forceinline__ void mark_written(DevState* S, uint64_t a) {
  const uint32_t p = wpage(a), bit = 1u << (p & 31);
  if (!(*(volatile uint32_t*)(S->wpages + (p >> 5)) & bit)) atomicOr(S->wpages + (p >> 5), bit);
}
__device__ __forceinline__ bool maybe_written(const DevState* S, uint64_t a) {
  const uint32_t p = wpage(a);
  return *(volatile const uint32_t*)(S->wpages + (p >> 5)) & (1u << (p & 31));
}

// One side's record, read or replaced as a unit (see SEQ_BITS in common.h).
struct ShadowRecord { unsigned long long p; uint32_t iid, s; };
__device__ __forceinline__ uint32_t seq_next(uint32_t f, uint32_t sh) {
  return (f & ~(SEQ_MASK << sh)) | ((((f >> sh) + 1) & SEQ_MASK) << sh);
}
__device__ __forceinline__ void seq_fence(bool gpu) { if (gpu) __threadfence(); else __threadfence_block(); }
// Make the side's count odd. Another callback updating the same side finishes first; nothing else is held while waiting.
// gpu: global shadow, read by every block; otherwise the shared shadow, read by one block's warps.
__device__ __forceinline__ void seq_begin(uint32_t* word, uint32_t sh, bool gpu) {
  for (;;) {
    const uint32_t f = *(volatile uint32_t*)word;
    if ((f >> sh) & 1) { replay_spin(word); continue; }   // another callback is updating this side: wait
    if (atomicCAS(word, f, seq_next(f, sh)) == f) break;   // otherwise only a concurrent change: retry
  }
  seq_fence(gpu);
}
__device__ __forceinline__ void seq_end(uint32_t* word, uint32_t sh, bool gpu) {
  seq_fence(gpu);
  for (;;) {   // only the other side's count (or adversarial bits) can change meanwhile
    const uint32_t f = *(volatile uint32_t*)word;
    if (atomicCAS(word, f, seq_next(f, sh)) == f) break;
  }
  seq_fence(gpu);
}
__device__ __forceinline__ void record_begin(ShadowEntry* e, uint32_t sh) { seq_begin(&e->flags, sh, true); }
__device__ __forceinline__ void record_end(ShadowEntry* e, uint32_t sh) { seq_end(&e->flags, sh, true); }
// A consistent copy of one side, taken while no callback updates it. kept: also the reader side's kept record.
// Many warps polling one word (every block at a grid barrier) replace its reader without pause, and an arrival that has to read
// that record would wait for a quiet moment that never comes: cuopt_gridsync did not finish on a T4 (Dec 25). So after a few
// tries it takes its turn at the record like the pollers.
constexpr uint32_t READ_TRIES = 8;
__device__ __forceinline__ ShadowRecord record_read(ShadowEntry* e, bool writer, ShadowRecord* kept = nullptr) {
  const uint32_t sh = writer ? WSEQ_SHIFT : RSEQ_SHIFT;
  for (uint32_t tries = 0;; ++tries) {
    if (tries == READ_TRIES) {
      record_begin(e, sh);
      const ShadowRecord r{*(volatile unsigned long long*)(writer ? &e->writer : &e->reader), *(volatile uint32_t*)(writer ? &e->writer_iid : &e->reader_iid),
                           *(volatile uint32_t*)(writer ? &e->writer_s : &e->reader_s)};
      if (kept) *kept = {*(volatile unsigned long long*)&e->kept, *(volatile uint32_t*)&e->kept_iid, *(volatile uint32_t*)&e->kept_s};
      record_end(e, sh);
      return r;
    }
    const uint32_t f1 = *(volatile const uint32_t*)&e->flags;
    if (!((f1 >> sh) & 1)) {
      __threadfence();
      ShadowRecord r;
      r.p = *(volatile const unsigned long long*)(writer ? &e->writer : &e->reader);
      r.iid = *(volatile const uint32_t*)(writer ? &e->writer_iid : &e->reader_iid);
      r.s = *(volatile const uint32_t*)(writer ? &e->writer_s : &e->reader_s);
      if (kept) *kept = {*(volatile const unsigned long long*)&e->kept, *(volatile const uint32_t*)&e->kept_iid, *(volatile const uint32_t*)&e->kept_s};
      __threadfence();
      const uint32_t f2 = *(volatile const uint32_t*)&e->flags;
      if (((f1 ^ f2) >> sh & SEQ_MASK) == 0 && *(volatile const unsigned long long*)(writer ? &e->writer : &e->reader) == r.p) return r;
    }
    replay_spin(&e->flags);
  }
}
// One- and two-byte accesses (half precision, packed indices) are recorded with the bytes of the word they do not touch, in the
// four top bits of the instruction ID: 0, a whole word, is what wider accesses leave. Two accesses with no byte in common never
// race. A warp's accesses to both halves of a word at one clock add up; anything else replaces the record, as for whole words, so
// two threads working on the two halves of one word can hide a third one's race at worst.
constexpr uint32_t IID_MASK = 0x0FFFFFFFu;
__device__ __forceinline__ uint32_t with_bytes(uint32_t iid, uint32_t size, uint64_t addr) {
  return size >= 4 ? iid : iid | (~(((1u << size) - 1u) << (addr & 3)) & 0xFu) << 28;
}
__device__ __forceinline__ bool share_bytes(uint32_t a, uint32_t b) { return ((a | b) >> 28) != 0xFu; }
// The record held is this very access; it stands for these bytes too, or has to be widened.
__device__ __forceinline__ bool covers_bytes(uint32_t held, uint32_t iid) { return ((held & ~iid) >> 28) == 0; }

// Replace this side's record; returns the previous one. A repeated access by the same warp keeps the earlier
// instruction ID and only refreshes the stamp, as before. A read that displaces another warp's read not ordered before it
// moves that one to the kept record, unless the record there is still needed (another warp's, also not ordered).
__device__ __forceinline__ ShadowRecord record_swap(const DevState* S, ShadowEntry* e, bool writer, unsigned long long cur, uint32_t iid,
                                                    uint32_t s, uint32_t block, uint32_t wib, uint32_t epoch) {
  const uint32_t sh = writer ? WSEQ_SHIFT : RSEQ_SHIFT;
  unsigned long long* p = writer ? &e->writer : &e->reader;
  uint32_t* i = writer ? &e->writer_iid : &e->reader_iid;
  uint32_t* st = writer ? &e->writer_s : &e->reader_s;
  // Whether the reads there are ordered before this one takes several loads, so it is found before the record is held, for the
  // records as they are now. If another read has replaced one by then, that one counts as not ordered: it is kept if there is
  // room, and what is kept stays.
  unsigned long long p0 = 0, k0 = 0;
  uint32_t s0 = 0, ks0 = 0;
  bool po = false, ko = false;
  if (!writer) {
    p0 = *(volatile unsigned long long*)p; s0 = *(volatile uint32_t*)st;
    k0 = *(volatile unsigned long long*)&e->kept; ks0 = *(volatile uint32_t*)&e->kept_s;
    po = (p0 & VALID) && p0 != cur && ordered(S, p0, s0, block, wib, epoch);
    ko = (k0 & VALID) && !po && ordered(S, k0, ks0, block, wib, epoch);
  }
  record_begin(e, sh);
  ShadowRecord prev{*(volatile unsigned long long*)p, *(volatile uint32_t*)i, *(volatile uint32_t*)st};
  if (!writer && (prev.p & VALID) && prev.p != cur && !(po && prev.p == p0 && prev.s == s0)) {
    const unsigned long long k = *(volatile unsigned long long*)&e->kept;
    if (!(k & VALID) || (p_block(k) == p_block(prev.p) && p_wib(k) == p_wib(prev.p)) ||
        (ko && k == k0 && *(volatile uint32_t*)&e->kept_s == ks0)) {
      *(volatile unsigned long long*)&e->kept = prev.p; *(volatile uint32_t*)&e->kept_iid = prev.iid; *(volatile uint32_t*)&e->kept_s = prev.s;
    }
  }
  if (prev.p != cur) { atomicExch(p, cur); *(volatile uint32_t*)i = iid; }
  else if (!covers_bytes(prev.iid, iid)) *(volatile uint32_t*)i = prev.iid & (iid | IID_MASK);
  *(volatile uint32_t*)st = s;
  record_end(e, sh);
  return prev;
}

__device__ void shadow_check(DevState* S, uint32_t iid, bool write, bool sync, uint32_t size, uint64_t addr, uint32_t block,
                             uint32_t wib, uint32_t epoch, uint32_t clock, uint32_t s, unsigned long long own_obs, bool cta, bool nc) {
  const uint32_t words = size < 4 ? 1u : size / 4;
  const uint32_t tag = with_bytes(iid, size, addr);
  prof(S, PROF_MEM); prof(S, PROF_MEM_WORDS, words);
  if (write) for (uint64_t pg = addr >> 12; pg <= (addr + size - 1) >> 12; ++pg) mark_written(S, pg << 12);
  const unsigned long long cur = pack(write, sync, wib, block, epoch, clock, cta);
  for (uint32_t w = 0; w < words; ++w) {
    const uint64_t a = addr + 4ull * w;
    ShadowEntry* e = shadow_of(S, a >> 2);
    if (!e) continue;
    // Publish this access first, fence, then read the other kind: of a write and a read racing on one word, at least
    // one sees the other (a check-then-update order lets both miss when two blocks hit the word at the same moment).
    // When the entry already holds this very access (same warp, kind, barrier epoch and clock, as in a spin loop or a
    // warp re-reading a word), it was published and fenced before: only the check is left, and it needs no fence.
    if (write) {
      // adversarial mode: (writer, old, size) are updated inside an odd sequence count, so a load that reads them while
      // they change (a torn record) is left alone instead of being given a value from another write
      if (S->adversarial) { atomicAdd(&e->flags, 0x10000u); __threadfence(); if (size >= 4) e->old = *(volatile const uint32_t*)a; }
      const unsigned long long held = *(volatile unsigned long long*)&e->writer;
      if (held != cur || *(volatile uint32_t*)&e->writer_s != s || !covers_bytes(*(volatile uint32_t*)&e->writer_iid, tag)) {
        const ShadowRecord prev = record_swap(S, e, true, cur, tag, s, block, wib, epoch);
        const unsigned long long pw = prev.p;
        if (pw == cur) prof(S, PROF_SAME);
        else if ((pw & VALID) && share_bytes(prev.iid, tag) && !morally_strong(pw, cur) && !((pw & F_SYNC) && own_obs && pw == own_obs) && !ordered(S, pw, prev.s, block, wib, epoch)) { if (S->flag_dbg & 64) why_unordered(S, pw, prev.s, block, wib, epoch); report(S, a, prev.iid & IID_MASK, iid, pw, cur, 1u); }
      } else prof(S, PROF_SAME);
      if (S->adversarial) {
        const uint32_t f = *(volatile uint32_t*)&e->flags;
        // a sub-word write leaves the word's recorded previous value unusable: a later load must not return a value from before it
        if (size < 4) atomicOr(&e->flags, OLD_BAD);
        else { atomicAnd(&e->flags, 0xFFFF0000u | SEQ_BITS); atomicOr(&e->flags, (size > 255 ? 255u : size) << 8); }   // OLD_BAD cleared
        (void)f; __threadfence(); atomicAdd(&e->flags, 0x10000u);
      }
      ShadowRecord rs[2];
      rs[0] = record_read(e, false, &rs[1]);
      for (const ShadowRecord& r : rs) {
        const unsigned long long pr = r.p;
        if ((pr & VALID) && share_bytes(r.iid, tag) && !morally_strong(pr, cur) && !ordered(S, pr, r.s, block, wib, epoch)) { if (S->flag_dbg & 64) why_unordered(S, pr, r.s, block, wib, epoch); report(S, a, r.iid & IID_MASK, iid, pr, cur, 2u); }
      }
    } else {
      const unsigned long long held = *(volatile unsigned long long*)&e->reader;
      if (held != cur || *(volatile uint32_t*)&e->reader_s != s || !covers_bytes(*(volatile uint32_t*)&e->reader_iid, tag)) { if (record_swap(S, e, false, cur, tag, s, block, wib, epoch).p == cur) prof(S, PROF_SAME); }
      else prof(S, PROF_SAME);
      ShadowRecord wr = record_read(e, true);
      if (!share_bytes(wr.iid, tag)) continue;
      wr.iid &= IID_MASK;
      const unsigned long long pw = wr.p;
      if (S->watch_log && wr.iid == S->watch_iid && (pw & VALID)) {
        const uint32_t k = atomicAdd(S->watch_log, 1u);
        if (k < 512) {
          uint32_t* r = S->watch_log + 8 + k * 6;
          r[0] = iid; r[1] = p_block(pw); r[2] = p_clock(pw); r[3] = block;
          r[4] = *(volatile const uint32_t*)(clock_of(S, block) + p_block(pw)); r[5] = (pw & F_SYNC) ? 1 : 0;
        }
      }
      if (nc) {   // SYNCSAN_CHECK_NC=strict: any other warp's write in this launch, ordered or not
        if ((pw & VALID) && (p_block(pw) != block || p_wib(pw) != wib)) report(S, a, wr.iid, iid, pw, cur, 4u);
        continue;
      }
      if ((pw & VALID) && !morally_strong(pw, cur) && !((pw & F_SYNC) && own_obs && pw == own_obs) && !ordered(S, pw, wr.s, block, wib, epoch)) {
        if (S->flag_dbg & 64) why_unordered(S, pw, wr.s, block, wib, epoch);
        report(S, a, wr.iid, iid, pw, cur, 0u);
        if (S->adversarial && block < S->nb && w < 4 && size >= 4) {   // a warp's own load: remember what it may legally read instead
          const uint32_t f1 = *(volatile uint32_t*)&e->flags;
          const uint32_t old = *(volatile uint32_t*)&e->old;
          __threadfence();
          const uint32_t f2 = *(volatile uint32_t*)&e->flags;
          const unsigned long long pw2 = *(volatile unsigned long long*)&e->writer;
          if ((f1 & 0x10000u) || ((f1 ^ f2) & ~(SEQ_MASK << RSEQ_SHIFT)) || pw2 != pw) { if (S->adv_torn) atomicAdd(S->adv_torn, 1u); }
          else if (f1 & OLD_BAD) { if (S->adv_torn) atomicAdd(S->adv_torn, 1u); }
          else {
            const uint32_t t = my_thread(S);
            S->adv_mask[t] |= 1u << w; S->adv_old[t * 4 + w] = old;
            if (((f1 >> 8) & 0xFF) != (size > 255 ? 255u : size) && S->adv_mixed) atomicAdd(S->adv_mixed, 1u);
          }
        }
      }
    }
  }
}

extern "C" __device__ __noinline__ void syncsan_mem(int pred, uint32_t iid, uint32_t flags, uint32_t size, uint64_t addr,
                                                    uint64_t pstate) {
  if (pred) check_access((DevState*)pstate, iid, flags, size, addr);
}

// The same check, inserted before a run of loads that precedes the instruction (see syncsan.cu: NVBit's patch right after
// an in-flight load can corrupt that load's destination on sm_90). The address is rebuilt from the instruction's own
// operands, read where the call sits; the loads in between write none of them. pred is the instruction's predicate
// register (1 when it has none), negated when flags has ACC_PRED_NEG.
extern "C" __device__ __noinline__ void syncsan_mem_hoisted(int pred, uint32_t iid, uint32_t flags, uint32_t size, uint32_t ra_lo,
                                                            uint32_t ra_hi, uint32_t ur_lo, uint32_t ur_hi, uint32_t imm,
                                                            uint64_t pstate) {
  if ((flags & ACC_PRED_NEG) ? pred : !pred) return;
  const uint64_t addr = hoisted_address(flags, ra_lo, ra_hi, ur_lo, ur_hi, imm);
  check_access((DevState*)pstate, iid, flags & ~(ACC_PRED_NEG | HOIST_MASK), size, addr);
}

// Takes syncsan_mem's arguments and does nothing (SYNCSAN_NOP=1): tells a fault NVBit's patching causes from one syncsan's
// checks cause.
extern "C" __device__ __noinline__ void syncsan_nop(int pred, uint32_t iid, uint32_t flags, uint32_t size, uint64_t addr, uint64_t pstate) {}

extern "C" __device__ __noinline__ void syncsan_bare() {}

// ---- async copies: the block's copy agent (see common.h) ----
__device__ __forceinline__ bool has_agents(const DevState* S) { return S->n > S->nb; }
// A shared-memory address as an offset into this block's shared memory. Generic addresses are converted; 32-bit
// shared::cluster addresses (what TMA and mbarrier operands carry in cluster launches: the CTA's rank in the upper bits,
// UPRMT URx, URrank, 0x654, URoff) are reduced to their offset, so a TMA's mbarrier and the try_wait on it match.
__device__ __forceinline__ uint32_t smem_off(uint64_t a) {
  return __isShared((const void*)a) ? (uint32_t)__cvta_generic_to_shared((const void*)a) : (uint32_t)a & 0xFFFFFFu;
}

// Issue: the agent starts from what the issuing block has seen, and ticks. Returns the copy's clock.
__device__ uint32_t agent_issue(DevState* S, uint32_t block) {
  const uint32_t a = S->nb + block;
  uint32_t* ar = clock_of(S, a); const uint32_t* br = clock_of(S, block);
  for (uint32_t i = 0; i < S->n; ++i) { const uint32_t v = *(volatile const uint32_t*)(br + i); if (v) atomicMax(ar + i, v); }
  return atomicAdd(ar + a, 1u) + 1;
}

// A wait a warp saw complete: everything the block's agent has done so far is ordered before what this warp does next,
// and before what the rest of the block does after its next barrier (bar_post) or this warp's next release (fence).
// (The agent's row holds nothing else the block hasn't seen: it only ever joins the block's own row.)
__device__ void agent_complete(DevState* S, uint32_t block) {
  const uint32_t a = S->nb + block, v = *(volatile const uint32_t*)(clock_of(S, a) + a);
  atomicMax(S->warp_agent + my_warp(S), v);
}

__device__ __forceinline__ bool leader() { return get_laneid() == (unsigned)(__ffs(__activemask()) - 1); }

// units: the size operand, in 16-byte units (cp.async.bulk of 256 bytes is UMOV UR5, 0x10; UBLKCP.G.S [UR6], [UR4], UR5).
// write: shared -> global (a write of global memory), else global -> shared (a read).
__device__ void sm_copy(DevState* S, uint32_t iid, bool to_shared, uint32_t smem, uint32_t mbar, uint32_t bytes);

extern "C" __device__ __noinline__ void syncsan_bulk_copy(int pred, uint32_t iid, uint32_t write, uint32_t lo, uint32_t hi, uint32_t units,
                                                         uint32_t smem, uint32_t mbar, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (!pred || !leader()) return;   // uniform operands: one copy per warp
  if (S->sm_vc) sm_copy(S, iid, write == 0, smem, mbar, units * 16);
  if (!has_agents(S)) return;
  const uint32_t block = linear_cta(S), c = agent_issue(S, block);
  shadow_check(S, iid, write != 0, false, units * 16, ((uint64_t)hi << 32) | lo, S->nb + block, linear_tid() >> 5,
               *(volatile uint32_t*)(S->epoch + my_warp(S)), c);
}

// DEPBAR (cp.async.bulk.wait_group, also cp.async's waits) or an mbarrier try_wait that returned true (ok != 0).
__device__ void sm_wait(DevState* S, bool mbar, uint32_t addr);

// DEPBAR (cp.async.bulk.wait_group, cp.async.wait_*: mbar = 0) or an mbarrier try_wait that returned true (ok != 0,
// mbar = 1, at shared address base + imm).
extern "C" __device__ __noinline__ void syncsan_async_wait(int pred, int ok, uint32_t mbar, uint64_t base, uint32_t imm, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (!pred || !ok || !leader()) return;
  if (has_agents(S)) agent_complete(S, linear_cta(S));
  if (S->sm_vc) sm_wait(S, mbar != 0, ((uint32_t)base + (uint32_t)(base >> 32) + imm) & 0xFFFFFFu);   // register + uniform + imm
}

__device__ const TmaDesc* tma_lookup(const DevState* S, uint64_t map) {
  unsigned long long h = 0xcbf29ce484222325ull;
  for (int i = 0; i < 16; ++i) { h ^= ((const unsigned long long*)map)[i]; h *= 0x100000001b3ull; }
  if (!h) h = 1;
  const uint32_t mask = (1u << TMA_BITS) - 1;
  for (uint32_t p = 0, i = (uint32_t)(h >> (64 - TMA_BITS)); p < 64; ++p, i = (i + 1) & mask) {
    const TmaDesc* d = S->tma + i;
    const unsigned long long k = *(volatile const unsigned long long*)&d->hash;
    if (k == h) return d;
    if (!k) return nullptr;
  }
  return nullptr;
}

// cp.async.bulk.tensor, tiled: kind 0 load (global -> shared), 1 store, 2 reduce (store-side atomic). The box at coordinates
// c[0..rank) is walked row by row (dimension 0 is contiguous), clipped to the tensor as the hardware clips it.
extern "C" __device__ __noinline__ void syncsan_tma(int pred, uint32_t iid, uint32_t kind, uint32_t map_lo, uint32_t map_hi, int32_t c0,
                                                   int32_t c1, int32_t c2, int32_t c3, int32_t c4, uint32_t smem, uint32_t mbar,
                                                   uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (!pred || !leader()) return;
  const uint64_t map = ((uint64_t)map_hi << 32) | map_lo;
  // The tensor map itself is read by the async proxy when the copy runs, not when it is issued. A map in global memory
  // (one a kernel rewrites in place, as k-grouped GEMMs do) is a 128-byte read by this block's copy agent, done by the
  // block's next wait that covers it (cp.async.bulk.wait_group.read, or the mbarrier the copy completes on), so a plain
  // store to the map before that wait races with it (DeepGEMM PR #343). Maps passed as kernel parameters or in constant
  // memory can't be written and aren't checked. Done before the lookup: a map rewritten on the device matches no
  // map the host encoded, so its box isn't decoded, but its own read still is.
  uint32_t clock = 0;
  if (S->tmap_read && has_agents(S) && __isGlobal((const void*)map)) {
    clock = agent_issue(S, linear_cta(S));
    shadow_check(S, iid, false, false, 128, map, S->nb + linear_cta(S), linear_tid() >> 5,
                 *(volatile uint32_t*)(S->epoch + my_warp(S)), clock);
  }
  const TmaDesc* d = tma_lookup(S, map);
  if (!d) { atomicAdd(S->n_dropped, 1u); return; }
  if (S->sm_vc) {   // the box lands in (or leaves from) shared memory densely: box elements x element size
    uint32_t box = (uint32_t)d->stride[0];
    for (uint32_t j = 0; j < d->rank; ++j) box *= d->box[j];
    sm_copy(S, iid, kind == 0, smem, mbar, box);
  }
  if (!has_agents(S)) return;
  const int32_t c[5] = {c0, c1, c2, c3, c4};
  const uint32_t block = linear_cta(S), a = S->nb + block, wib = linear_tid() >> 5;
  if (!clock) clock = agent_issue(S, block);
  const uint32_t epoch = *(volatile uint32_t*)(S->epoch + my_warp(S));
  const unsigned long long e = d->stride[0];
  const long long lo = c[0] < 0 ? 0 : c[0], hi = (long long)c[0] + d->box[0] > (long long)d->dim[0] ? (long long)d->dim[0] : (long long)c[0] + d->box[0];
  if (hi <= lo) return;
  uint32_t rows = 1;
  for (uint32_t j = 1; j < d->rank; ++j) rows *= d->box[j];
  for (uint32_t r = 0; r < rows; ++r) {
    unsigned long long off = d->base + lo * e;
    bool in = true;
    for (uint32_t j = 1, q = r; j < d->rank; ++j) {
      const long long k = (long long)c[j] + q % d->box[j]; q /= d->box[j];
      if (k < 0 || k >= (long long)d->dim[j]) { in = false; break; }
      off += k * d->stride[j];
    }
    // A TMA load is checked only where this launch has written (weights it streams in are never written, and checking
    // every byte of them is most of a run's time). It can miss a later write racing with the load on a fresh page.
    const uint32_t bytes = (uint32_t)((hi - lo) * e);
    bool written = kind != 0;
    for (uint64_t pg = off >> 12; in && !written && pg <= (off + bytes - 1) >> 12; ++pg) written = maybe_written(S, pg << 12);
    if (in && written)
      shadow_check(S, iid, kind != 0, kind == 2, bytes, off, a, wib, epoch, clock);
  }
}


// ======================================================================================================================
// Shared memory (v4): per-warp vector clocks inside each block, with the block's copy engine as two more slots.
// ======================================================================================================================
__device__ __forceinline__ uint32_t* sm_row(const DevState* S, uint32_t b, uint32_t slot) { return S->sm_vc + (size_t)b * SM_BLOCK + slot * SM_ROW; }
__device__ __forceinline__ void sm_join(uint32_t* dst, const uint32_t* src) {
  for (uint32_t i = 0; i < SM_SLOTS; ++i) { const uint32_t v = *(volatile const uint32_t*)(src + i); if (v) atomicMax(dst + i, v); }
}
// release: everything the slot has seen, and its own accesses so far, go into x; then the slot's own clock ticks
__device__ __forceinline__ void sm_release(const DevState* S, uint32_t b, uint32_t slot, uint32_t* x) {
  uint32_t* r = sm_row(S, b, slot); sm_join(x, r); atomicAdd(r + slot, 1u);
}
__device__ __forceinline__ void sm_acquire(const DevState* S, uint32_t b, uint32_t slot, const uint32_t* x) { sm_join(sm_row(S, b, slot), x); }

constexpr unsigned long long SM_VALID = 1ull << 63, SM_WRITE = 1ull << 62, SM_SYNC = 1ull << 61, SM_REL = 1ull << 60, SM_PLAIN = 1ull << 59;
__device__ __forceinline__ uint32_t sm_slot_of(unsigned long long p) { return (uint32_t)(p >> 32) & 63; }

__device__ SmShadow* sm_shadow_of(DevState* S, unsigned long long key) {
  const uint32_t mask = (1u << S->sm_shadow_bits) - 1;
  uint32_t idx = slot_hash(key, S->sm_shadow_bits);
  for (uint32_t p = 0; p < PROBE; ++p, idx = (idx + 1) & mask) {
    SmShadow* e = S->sm_shadow + idx;
    const unsigned long long k = *(volatile unsigned long long*)&e->key;
    if (k == key) return e;
    if (k == 0) { const unsigned long long old = atomicCAS(&e->key, 0ull, key); if (old == 0 || old == key) return e; }
  }
  atomicAdd(S->n_dropped, 1u);
  return nullptr;
}


__device__ void sm_report(DevState* S, uint32_t off, uint32_t iid_prev, uint32_t iid_cur, uint32_t b, unsigned long long prev,
                          uint32_t slot, uint32_t kind) {
  if (kind < 3 && slot < 32 && sm_slot_of(prev) < 32 && (*(volatile uint32_t*)(S->flag_over + b) & 2u)) { atomicAdd(S->n_flag_over, 1u); return; }
  if (!first_of_pair(S, iid_prev, iid_cur, kind, 1)) return;
  const unsigned int i = atomicAdd(S->n_records, 1u);
  if (i >= MAX_RECORDS) return;
  RaceRecord& r = S->records[i];
  r.addr = off; r.iid_prev = iid_prev; r.iid_cur = iid_cur; r.warp_prev = b * 64 + sm_slot_of(prev); r.warp_cur = b * 64 + slot;
  r.kind = kind; r.space = 1;
  __threadfence_system();
  r.ready = 1;
}

// One access by `slot` of block b at its clock `clock`, to [off, off + size) of the block's shared memory.
// rel: a write that is a release through this location (flag clocks), or a read that acquired one. Such a pair is the
// flag's own handoff: SASS shows no strength on shared accesses, so it counts as the strong pair st.release.cta /
// ld.acquire.cta compile to.
// The shared shadow's records, read or replaced as a unit like ShadowEntry's (pf: the writer's proxy fence count).
struct SmRecord { unsigned long long p; uint32_t iid, pf; };
__device__ __forceinline__ SmRecord sm_record_read(SmShadow* e, bool writer, SmRecord* kept = nullptr) {
  const uint32_t sh = writer ? WSEQ_SHIFT : RSEQ_SHIFT;
  for (uint32_t tries = 0;; ++tries) {
    if (tries == READ_TRIES) {   // as in record_read
      seq_begin(&e->seq, sh, false);
      const SmRecord r{*(volatile unsigned long long*)(writer ? &e->writer : &e->reader), *(volatile uint32_t*)(writer ? &e->writer_iid : &e->reader_iid),
                       writer ? *(volatile uint32_t*)&e->writer_pf : 0};
      if (kept) *kept = {*(volatile unsigned long long*)&e->kept, *(volatile uint32_t*)&e->kept_iid, 0};
      seq_end(&e->seq, sh, false);
      return r;
    }
    const uint32_t f1 = *(volatile const uint32_t*)&e->seq;
    if (!((f1 >> sh) & 1)) {
      __threadfence_block();
      SmRecord r;
      r.p = *(volatile const unsigned long long*)(writer ? &e->writer : &e->reader);
      r.iid = *(volatile const uint32_t*)(writer ? &e->writer_iid : &e->reader_iid);
      r.pf = writer ? *(volatile const uint32_t*)&e->writer_pf : 0;
      if (kept) *kept = {*(volatile const unsigned long long*)&e->kept, *(volatile const uint32_t*)&e->kept_iid, 0};
      __threadfence_block();
      const uint32_t f2 = *(volatile const uint32_t*)&e->seq;
      if (((f1 ^ f2) >> sh & SEQ_MASK) == 0 && *(volatile const unsigned long long*)(writer ? &e->writer : &e->reader) == r.p) return r;
    }
    replay_spin(&e->seq);
  }
}
__device__ __forceinline__ bool sm_ordered(const uint32_t* me, uint32_t slot, unsigned long long p) {
  const uint32_t ps = sm_slot_of(p);
  return ps == slot || *(volatile const uint32_t*)(me + ps) >= (uint32_t)p;
}
// Replace this side's record and return the previous one. set_pf: a warp's write records the block's proxy fence count.
// A displaced read that is not ordered before this one is kept, as in record_swap (me, slot: this access's clock row).
__device__ __forceinline__ SmRecord sm_record_swap(SmShadow* e, bool writer, unsigned long long cur, uint32_t iid, bool set_pf, uint32_t pf,
                                                   const uint32_t* me, uint32_t slot) {
  const uint32_t sh = writer ? WSEQ_SHIFT : RSEQ_SHIFT;
  unsigned long long* p = writer ? &e->writer : &e->reader;
  uint32_t* i = writer ? &e->writer_iid : &e->reader_iid;
  seq_begin(&e->seq, sh, false);
  SmRecord prev{*(volatile unsigned long long*)p, *(volatile uint32_t*)i, writer ? *(volatile uint32_t*)&e->writer_pf : 0};
  if (!writer && (prev.p & SM_VALID) && prev.p != cur && !sm_ordered(me, slot, prev.p)) {
    const unsigned long long k = *(volatile unsigned long long*)&e->kept;
    if (!(k & SM_VALID) || sm_slot_of(k) == sm_slot_of(prev.p) || sm_ordered(me, slot, k)) {
      *(volatile unsigned long long*)&e->kept = prev.p; *(volatile uint32_t*)&e->kept_iid = prev.iid;
    }
  }
  if (prev.p != cur) { atomicExch(p, cur); *(volatile uint32_t*)i = iid; }
  else if (!covers_bytes(prev.iid, iid)) *(volatile uint32_t*)i = prev.iid & (iid | IID_MASK);
  if (set_pf) *(volatile uint32_t*)&e->writer_pf = pf;
  seq_end(&e->seq, sh, false);
  return prev;
}

__device__ void sm_check(DevState* S, uint32_t iid, bool write, bool sync, uint32_t size, uint32_t off, uint32_t b, uint32_t slot,
                         uint32_t clock, bool rel = false, bool plain = false) {
  if (!S->sm_shadow) return;   // shared clocks kept for warp-level ordering, shared accesses not checked
  const uint32_t* me = sm_row(S, b, slot);
  const unsigned long long cur = SM_VALID | (write ? SM_WRITE : 0) | ((sync || rel) ? SM_SYNC : 0) | (rel ? SM_REL : 0) | (plain ? SM_PLAIN : 0) |
                                 ((unsigned long long)slot << 32) | clock;
  sync = sync || rel;
  auto ordered = [&](unsigned long long p) { return sm_ordered(me, slot, p); };
  const uint32_t words = size < 4 ? 1u : size / 4, tag = with_bytes(iid, size, off);
  for (uint32_t w = 0; w < words; ++w) {
    const uint32_t o = off + 4 * w;
    SmShadow* e = sm_shadow_of(S, (((unsigned long long)b << 32) | (o >> 2)) + 1);
    if (!e) continue;
    if (write) {
      const unsigned long long held = *(volatile unsigned long long*)&e->writer;
      const bool warp = slot < 32 && S->sm_pf;   // a warp's (generic-proxy) write records the proxy fence count
      const uint32_t pf = warp ? *(volatile const uint32_t*)(S->sm_pf + b) : 0;
      if (held != cur || (warp && *(volatile uint32_t*)&e->writer_pf != pf) || !covers_bytes(*(volatile uint32_t*)&e->writer_iid, tag)) {
        const SmRecord prev = sm_record_swap(e, true, cur, tag, warp, pf, me, slot);
        const unsigned long long pw = prev.p;
        if (pw != cur && (pw & SM_VALID) && share_bytes(prev.iid, tag) && !((pw & SM_SYNC) && sync) && !ordered(pw)) sm_report(S, o, prev.iid & IID_MASK, iid, b, pw, slot, 1u);
      }
      SmRecord rs[2];
      rs[0] = sm_record_read(e, false, &rs[1]);
      for (const SmRecord& r : rs) {
        const unsigned long long pr = r.p;
        // Allow possible spinning loads unless PTX proves the earlier read was weak.
        if ((pr & SM_VALID) && share_bytes(r.iid, tag) && !((pr & SM_SYNC) && sync) && (!rel || (pr & SM_PLAIN)) && !ordered(pr)) sm_report(S, o, r.iid & IID_MASK, iid, b, pr, slot, 2u);
      }
    } else {
      const unsigned long long held = *(volatile unsigned long long*)&e->reader;
      if (held != cur || !covers_bytes(*(volatile uint32_t*)&e->reader_iid, tag)) sm_record_swap(e, false, cur, tag, false, 0, me, slot);
      const SmRecord wr = sm_record_read(e, true);
      const unsigned long long pw = wr.p;
      if ((pw & SM_VALID) && share_bytes(wr.iid, tag) && !((pw & SM_SYNC) && sync) && (plain || !(pw & SM_REL)) && !ordered(pw)) sm_report(S, o, wr.iid & IID_MASK, iid, b, pw, slot, 0u);
    }
  }
}

// A warp's own shared access (LDS / STS / ATOMS / generic to shared). Lanes of a warp on one word: one checks for all.
__device__ void sm_access(DevState* S, uint32_t iid, uint32_t flags, uint32_t size, uint32_t off) {
  const bool write = flags & ACC_WRITE, sync = flags & (ACC_STRONG | ACC_ATOMIC);
  const uint32_t b = linear_cta(S), w = linear_tid() >> 5, t = my_thread(S);
  // flag clocks: a shared store or atomic after a fence releases; a shared load or atomic acquires a release (see common.h)
  bool rel = false;
  // An explicitly weak store cannot form the strong store part of a
  // release pattern. Leave the fence for a subsequent strong store.
  const bool plain = (flags & ACC_PLAIN_SHARED) != 0;
  // Any shared store may be a flag, so here only the first one after a fence releases it: otherwise all of a warp's ordinary
  // stores after a fence would. A global strong write can still release that fence.
  uint32_t wf = 0;
  if (!plain && write) {
    wf = S->fence_once[2 * t + 1];
    if (wf) S->fence_once[2 * t + 1] = 0;
    else { bool used = false; wf = fence_of(S, t, b, w, used); if (used) wf = 0; }
  }
  const bool deferred = (flags & ACC_DEFER_SHARED) && S->pending_shared;
  if (deferred) {
    // Record before coalescing: a nonleader lane may execute the matching fence.
    uint32_t slot = 0;
    if (flag_find(S, b, off, false, &slot)) {
      if (S->flag_dbg & FLAG_SNAPSHOT) snapshot_poll(S, t, slot);
      else defer_shared_flag(S->pending_shared[t], slot);
    }
  }
  // every lane, not only the one that checks for its peers: any of them can be the next to be seen
  if (S->flags_on && !plain && !deferred && (!write || (flags & ACC_ATOMIC))) S->open_load[t] = OPEN_SHARED | off;
  const unsigned peers = __match_any_sync(__activemask(), off);
  if (get_laneid() != (unsigned)(__ffs(peers) - 1)) return;
  if (write && wf) { flag_release(S, b, w, off, wf - 1); rel = true; }
  if (!plain && !deferred && (!write || (flags & ACC_ATOMIC))) {
    uint32_t slot = 0;
    const uint32_t* x = S->flags_on ? flag_find(S, b, off, false, &slot) : nullptr;
    if (x) { flag_acquire(S, b, w, off); rel = true; }
  }
  sm_check(S, iid, write, sync || deferred, size, off, b, w, *(volatile uint32_t*)(sm_row(S, b, w) + w), rel, plain);
}

// An async copy's shared-memory side, as the copy engine's slot: it starts from what the issuing warp has seen.
__device__ uint32_t sm_agent_issue(const DevState* S, uint32_t b, uint32_t w, uint32_t agent) {
  uint32_t* a = sm_row(S, b, agent);
  sm_join(a, sm_row(S, b, w));
  return atomicAdd(a + agent, 1u) + 1;
}

// The mbarrier's clock (created on first use in this block; untracked, returns null, when the block's table is full).
__device__ uint32_t* sm_mbar(const DevState* S, uint32_t b, uint32_t addr) {
  const unsigned long long key = (unsigned long long)addr + 1;
  unsigned long long* keys = S->sm_mbar_key + (size_t)b * SM_TAB;
  for (uint32_t p = 0, i = (addr >> 3) % SM_MBARS; p < SM_MBARS; ++p, i = (i + 1) % SM_MBARS) {
    unsigned long long k = *(volatile unsigned long long*)(keys + i);
    if (k == 0) { k = atomicCAS(keys + i, 0ull, key); if (k == 0) k = key; }
    if (k == key) return S->sm_mbar + ((size_t)b * SM_TAB + i) * SM_SLOTS;
  }
  atomicAdd(S->n_sync_dropped, 1u);
  return nullptr;
}

// A flag's clock in block b's table (the flag half of the mbarrier table, under the flag's key), or null; create = false
// only looks. slot: the entry's index into the whole table (for wmbar). A full flag half counts as dropped sync.
__device__ uint32_t* flag_find(const DevState* S, uint32_t b, uint32_t key, bool create, uint32_t* slot) {
  if (!S->sm_mbar_key || b >= S->nb) return nullptr;
  const unsigned long long k1 = (unsigned long long)key + 1;
  unsigned long long* keys = S->sm_mbar_key + (size_t)b * SM_TAB + SM_MBARS;
  for (uint32_t p = 0, i = (key >> 3) % SM_FLAGS; p < SM_FLAGS; ++p, i = (i + 1) % SM_FLAGS) {
    unsigned long long k = *(volatile unsigned long long*)(keys + i);
    if (k == 0) {
      if (!create) return nullptr;
      k = atomicCAS(keys + i, 0ull, k1); if (k == 0) k = k1;
    }
    if (k == k1) { *slot = (uint32_t)b * SM_TAB + SM_MBARS + i; return S->sm_mbar + (size_t)*slot * SM_SLOTS; }
  }
  if (create) atomicOr(S->flag_over + b, key < (1u << 24) ? 2u : 1u);   // no room: pairs between this block's warps are unknown now
  return nullptr;
}
// Warp w of block b releases through the flag `key`: what it has seen, and its own accesses up to its fence (`at`, its
// own clock then), go into the flag's clock, with what it has acquired from other blocks (warp-level ordering).
// Is the flag known, or its block's table less than half full? A write that only releases a used fence again takes a place no further.
__device__ bool flag_room(const DevState* S, uint32_t b, uint32_t key) {
  uint32_t slot = 0, n = 0;
  if (flag_find(S, b, key, false, &slot)) return true;
  if (!S->sm_mbar_key || b >= S->nb) return false;
  for (uint32_t i = 0; i < SM_FLAGS; ++i) n += *(volatile unsigned long long*)(S->sm_mbar_key + (size_t)b * SM_TAB + SM_MBARS + i) != 0;
  return n < SM_FLAGS / 2;
}
__device__ void flag_release(DevState* S, uint32_t b, uint32_t w, uint32_t key, uint32_t at) {
  if (!S->sm_vc || !S->flags_on || (S->flag_dbg & 2)) return;
  uint32_t slot = 0;
  uint32_t* x = flag_find(S, b, key, true, &slot);
  if (!x) return;
  const uint32_t* z = S->wo && S->snap && at != 0xFFFFFFFEu ? snap_of(S, b, w) : nullptr;   // as in check_access: what it had seen at the fence
  const bool old = z && z[1] == at + 1;
  const uint32_t* r = old ? z + SNAP_HEAD : sm_row(S, b, w);
  for (uint32_t i = 0; i < SM_SLOTS; ++i) { const uint32_t v = (i == w && at != 0xFFFFFFFEu) ? at : *(volatile const uint32_t*)(r + i); if (v) atomicMax(x + i, v); }
  if (S->wo) join1(S, S->wmbar + (size_t)slot * S->n, old ? z + SNAP_HEAD + SM_SLOTS : wrow_of(S, b, w));
  __threadfence();
  // The warp's own clock ticks (bit 16, on by default since Dec 26), so that its accesses after the release aren't covered by it, as
  // a vector clock release does. Without the bit they count as released up to the warp's next barrier, and a race on them is missed.
  // It was off from November, when puzzle 7's correct grid barrier and a PDL repro were reported with it.
  // Bit 128 tests only shared publications. Shared offsets are 24 bits,
  // whereas gkey() always sets bit 31. Do not change global-only protocols.
  if ((S->flag_dbg & 16) || ((S->flag_dbg & 128) && key < (1u << 24)))
    atomicAdd(sm_row(S, b, w) + w, 1u);
}
// A strong write (or RMW) of a global flag, on its exact clock. The check runs before the write, so writes of two threads can
// land in the other order. Each store and each releasing RMW is counted in flag_busy until its thread is seen again; a store
// replaces the clock only if none was in flight, and adds to it otherwise. A releasing RMW that overlaps another write may have
// had its part replaced though it ran later: the flag is then marked fuzzy, and reads use the accumulated clock until the next
// clean store.
__device__ void flag_write(DevState* S, uint32_t t, uint32_t b, uint32_t w, uint32_t key, bool atomic, bool release, uint32_t at) {
  if (atomic && !release) return;   // continues the chain and adds nothing
  uint32_t slot = 0;
  if (!flag_find(S, b, key, false, &slot)) return;
  const uint32_t i = (slot / SM_TAB) * SM_FLAGS + (slot % SM_TAB - SM_MBARS);
  uint32_t* cur = S->flag_cur + (size_t)i * SM_SLOTS;
  const uint32_t* z = release && S->wo && S->snap && at != 0xFFFFFFFEu ? snap_of(S, b, w) : nullptr;
  const uint32_t* r = z && z[1] == at + 1 ? z + SNAP_HEAD : sm_row(S, b, w);
  const uint32_t before = atomicAdd(S->flag_busy + i, 1u);
  S->flag_mine[t] = i + 1; S->open_load[t] |= OPEN_WRITE;
  __threadfence();
  bool replace = !atomic && (before & ~FLAG_FUZZY) == 0;
  uint32_t ver = 0;
  if (replace) { ver = *(volatile uint32_t*)(S->flag_ver + i); replace = !(ver & 1u) && atomicCAS(S->flag_ver + i, ver, ver + 1u) == ver; }
  if (replace) __threadfence();
  for (uint32_t k = 0; k < SM_SLOTS; ++k) {
    const uint32_t v = !release ? 0u : (k == w && at != 0xFFFFFFFEu) ? at : *(volatile const uint32_t*)(r + k);
    if (replace) *(volatile uint32_t*)(cur + k) = v; else if (v) atomicMax(cur + k, v);
  }
  __threadfence();
  if (replace) {
    if ((atomicAdd(S->flag_busy + i, 0u) & ~FLAG_FUZZY) == 1u) atomicAnd(S->flag_busy + i, ~FLAG_FUZZY);
    else atomicOr(S->flag_busy + i, FLAG_FUZZY);      // someone came in while it was being replaced
    __threadfence();
    atomicAdd(S->flag_ver + i, 1u);
  } else if (atomic && (before & ~FLAG_FUZZY)) atomicOr(S->flag_busy + i, FLAG_FUZZY);
}
// The version of a flag's exact clock for a read about to run, or FLAG_UNSURE when a write in flight leaves open which value it
// will see.
__device__ uint32_t flag_version(const DevState* S, uint32_t b, uint32_t key) {
  uint32_t slot = 0;
  if (!flag_find(S, b, key, false, &slot)) return FLAG_UNSURE;
  const uint32_t i = (slot / SM_TAB) * SM_FLAGS + (slot % SM_TAB - SM_MBARS);
  const uint32_t v = *(volatile const uint32_t*)(S->flag_ver + i);
  __threadfence();
  return *(volatile const uint32_t*)(S->flag_busy + i) || (v & 1u) ? FLAG_UNSURE : v;
}
__device__ void flag_acquire(DevState* S, uint32_t b, uint32_t w, uint32_t key, uint32_t fv) {
  if (!S->sm_vc || !S->flags_on || (S->flag_dbg & 4)) return;
  uint32_t slot = 0;
  if (!flag_find(S, b, key, false, &slot)) return;
  if (fv != FLAG_UNSURE) {
    const uint32_t i = (slot / SM_TAB) * SM_FLAGS + (slot % SM_TAB - SM_MBARS);
    uint32_t v[SM_SLOTS];
    for (uint32_t k = 0; k < SM_SLOTS; ++k) v[k] = *(volatile const uint32_t*)(S->flag_cur + (size_t)i * SM_SLOTS + k);
    __threadfence();
    if (*(volatile const uint32_t*)(S->flag_ver + i) == fv) {   // not replaced since the read's check: this is what it saw, or more
      uint32_t* row = sm_row(S, b, w);
      for (uint32_t k = 0; k < SM_SLOTS; ++k) if (v[k]) atomicMax(row + k, v[k]);
      if (S->wo) join1(S, wrow_of(S, b, w), S->wmbar + (size_t)slot * S->n);
      return;
    }
  }
  flag_acquire_slot(S, b, w, slot);
}
__device__ void flag_acquire_slot(DevState* S, uint32_t b, uint32_t w, uint32_t slot) {
  if (S->flag_dbg & 4) return;
  sm_acquire(S, b, w, S->sm_mbar + (size_t)slot * SM_SLOTS);
  if (S->wo) join1(S, wrow_of(S, b, w), S->wmbar + (size_t)slot * S->n);
}


// Before BAR.SYNC / BAR.RED / BAR.ARV id: the warp releases into the barrier's clock.
extern "C" __device__ __noinline__ void syncsan_bar_pre(int pred, uint32_t neg, uint32_t id, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  settle_load(S);
  if ((neg ? pred : !pred) || !leader()) return;
  const uint32_t b = linear_cta(S);
  // global: copies this warp waited for are, after the barrier, ordered before every warp of the block
  if (const uint32_t v = S->warp_agent[my_warp(S)]) if (S->n > S->nb) atomicMax(clock_of(S, b) + S->nb + b, v);
  if (!S->sm_vc) return;
  const uint32_t w = linear_tid() >> 5;
  if (S->wo) {   // what this warp acquired goes to the warps that wait at the barrier
    if (id == 0xFFFFFFFFu) for (uint32_t k = 0; k < SM_BARS; ++k) join1(S, S->wbar + ((size_t)b * SM_BARS + k) * S->n, wrow_of(S, b, w));
    else join1(S, S->wbar + ((size_t)b * SM_BARS + id % SM_BARS) * S->n, wrow_of(S, b, w));
  }
  if (id == 0xFFFFFFFFu) {   // the id register couldn't be read where the call sits: release into every barrier
    uint32_t* r = sm_row(S, b, w);
    for (uint32_t k = 0; k < SM_BARS; ++k) sm_join(S->sm_bar + ((size_t)b * SM_BARS + k) * SM_SLOTS, r);
    atomicAdd(r + w, 1u);
    return;
  }
  sm_release(S, b, w, S->sm_bar + ((size_t)b * SM_BARS + (id % SM_BARS)) * SM_SLOTS);
}

// mbarrier arrive (SYNCS.ARRIVE.*): a release into the mbarrier's clock.
extern "C" __device__ __noinline__ void syncsan_mbar_arrive(int pred, uint32_t neg, uint64_t base, uint32_t imm, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  settle_load(S);
  if ((neg ? pred : !pred) || !S->sm_vc || !leader()) return;
  const uint32_t b = linear_cta(S);
  if (uint32_t* m = sm_mbar(S, b, ((uint32_t)base + (uint32_t)(base >> 32) + imm) & 0xFFFFFFu)) {
    if (S->wo) join1(S, S->wmbar + (size_t)((m - S->sm_mbar) / SM_SLOTS) * S->n, wrow_of(S, b, linear_tid() >> 5));
    sm_release(S, b, linear_tid() >> 5, m);
  }
}

// cp.async (LDGSTS) destination: the copy engine writes it, done at the issuing thread's DEPBAR.
extern "C" __device__ __noinline__ void syncsan_ldgsts_dst(int pred, uint32_t iid, uint32_t size, uint64_t addr, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  const unsigned act = __activemask();
  if (!S->sm_vc) return;
  const uint32_t b = linear_cta(S), w = linear_tid() >> 5;
  const int lead = __ffs(act) - 1;
  uint32_t c = 0;
  if ((int)get_laneid() == lead) c = sm_agent_issue(S, b, w, SM_AGENT_WAIT);
  c = __shfl_sync(act, c, lead);
  if (!pred) return;
  const uint32_t off = smem_off(addr);
  const unsigned peers = __match_any_sync(__activemask(), off);
  if (get_laneid() != (unsigned)(__ffs(peers) - 1)) return;
  sm_check(S, iid, true, false, size, off, b, SM_AGENT_WAIT, c);
}

__device__ void sm_bar_acquire(DevState* S, uint32_t id) {
  if (!S->sm_vc) return;
  const uint32_t b = linear_cta(S);
  if (S->wo) join1(S, wrow_of(S, b, linear_tid() >> 5), S->wbar + ((size_t)b * SM_BARS + (id % SM_BARS)) * S->n);
  sm_acquire(S, b, linear_tid() >> 5, S->sm_bar + ((size_t)b * SM_BARS + (id % SM_BARS)) * SM_SLOTS);
}

__device__ void sm_wait(DevState* S, bool mbar, uint32_t addr) {
  const uint32_t b = linear_cta(S), w = linear_tid() >> 5;
  if (!mbar) { sm_acquire(S, b, w, sm_row(S, b, SM_AGENT_WAIT)); return; }   // DEPBAR: the warp's cp.async / bulk-store reads are done
  if (const uint32_t* m = sm_mbar(S, b, addr)) {
    if (S->wo) join1(S, wrow_of(S, b, w), S->wmbar + (size_t)((m - S->sm_mbar) / SM_SLOTS) * S->n);
    sm_acquire(S, b, w, m);
  }
}

// The shared side of a bulk or TMA copy issued by this warp. to_shared: a load, written by SM_AGENT_MBAR and completed
// through the mbarrier at `mbar` (its clock gets the agent's now, which waiters pick up once the phase completes);
// otherwise a store, read by SM_AGENT_WAIT and completed at the issuer's DEPBAR.
__device__ void sm_copy(DevState* S, uint32_t iid, bool to_shared, uint32_t smem, uint32_t mbar, uint32_t bytes) {
  const uint32_t b = linear_cta(S), w = linear_tid() >> 5, agent = to_shared ? SM_AGENT_MBAR : SM_AGENT_WAIT;
  const uint32_t c = sm_agent_issue(S, b, w, agent);
  const uint32_t off = smem_off(smem);
  // One thread checks a copy's whole box; a megakernel streams its weights through shared memory this way, so checking
  // every word makes it crawl. The copy is checked at one word per SM_COPY_STRIDE bytes: the warps that read or write the
  // box touch those words too, so a race with the copy is still seen there.
  // A copy that reads shared memory (a bulk or TMA store) reads it through the async proxy: a warp's generic write to it
  // must be followed by a fence.proxy.async (in the writing thread or later in the causality chain). If no thread of the
  // block executed one between the write and the copy's issue, there is none in any chain: that is a race the PTX model
  // reports as a proxy ordering failure.
  if (!to_shared && S->sm_pf && S->sm_shadow) {
    const uint32_t* me = sm_row(S, b, agent);
    const uint32_t pf = *(volatile const uint32_t*)(S->sm_pf + b);
    for (uint32_t o = 0; o < bytes; o += SM_COPY_STRIDE) {
      SmShadow* e = sm_shadow_of(S, (((unsigned long long)b << 32) | ((off + o) >> 2)) + 1);
      if (!e) continue;
      const SmRecord wr = sm_record_read(e, true);
      const unsigned long long pw = wr.p;
      const uint32_t ps = sm_slot_of(pw);
      if ((pw & SM_VALID) && (pw & SM_WRITE) && ps < 32 && *(volatile const uint32_t*)(me + ps) >= (uint32_t)pw && wr.pf == pf)
        sm_report(S, off + o, wr.iid & IID_MASK, iid, b, pw, agent, 3u);
    }
  }
  for (uint32_t o = 0; o < bytes; o += SM_COPY_STRIDE) sm_check(S, iid, to_shared, false, 4, off + o, b, agent, c);
  if (to_shared) if (uint32_t* m = sm_mbar(S, b, smem_off(mbar))) sm_join(m, sm_row(S, b, agent));
}

// SYNCSAN_DELAY=offset:ns[,offset:ns...]: hold each warp this long right before the instruction at that offset, to turn a
// reported race into an observed one (delay the earlier access of a pair and see whether the later one reads stale data).
extern "C" __device__ __noinline__ void syncsan_delay(int pred, uint32_t ns) {
  if (!pred) return;
  const long long end = clock64() + (long long)ns * 2;   // ~2 cycles per ns at the clocks these GPUs run
  while (clock64() < end) __nanosleep(1000);
}

// SYNCSAN_ADVERSARIAL: a plain load not ordered after the last write of a word may, by the PTX memory model, still return
// the value that write replaced. This makes it do so: the load's address register is pointed at a per-thread copy holding
// the previous value of each racing word (the current value of the others). Only loads whose destination overwrites their
// own 64-bit address register are eligible (LDG.E.128 R8, [R8.64]): changing the register then leaves nothing behind.
// ra: the address register; the effective address is ra + (uniform offset + immediate), so the same delta is kept.
__device__ void adv_substitute(DevState* S, uint32_t t, uint32_t size, uint64_t addr, uint32_t ra) {
  const uint32_t m = S->adv_mask[t];
  if (!m || size > 16) return;
  uint32_t* sc = S->adv_scratch + (size_t)t * 4;
  // SYNCSAN_ADVERSARIAL=control: the same redirection with every word's current value (checks the mechanism alone)
  for (uint32_t w = 0; w < size / 4; ++w)
    sc[w] = ((m >> w) & 1) && S->adversarial == 1 ? S->adv_old[t * 4 + w] : *(volatile const uint32_t*)(addr + 4ull * w);
  __threadfence();
  const uint64_t base = ((uint64_t)(uint32_t)nvbit_read_reg(ra + 1) << 32) | (uint32_t)nvbit_read_reg(ra);
  const uint64_t moved = (uint64_t)sc - (addr - base);
  nvbit_write_reg(ra, (int32_t)(uint32_t)moved);
  nvbit_write_reg(ra + 1, (int32_t)(uint32_t)(moved >> 32));
  atomicAdd(S->adv_count, 1u);
}

extern "C" __device__ __noinline__ void syncsan_mem_adv(int pred, uint32_t iid, uint32_t flags, uint32_t size, uint64_t addr,
                                                        uint32_t ra, uint64_t pstate) {
  if (!pred) return;
  DevState* S = (DevState*)pstate;
  const uint32_t t = my_thread(S);
  S->adv_mask[t] = 0;
  check_access(S, iid, flags, size, addr);
  adv_substitute(S, t, size, addr, ra);
}

// The same, placed before a run of loads (the sm_90 hazard; none of those loads reads or writes ra).
extern "C" __device__ __noinline__ void syncsan_mem_hoisted_adv(int pred, uint32_t iid, uint32_t flags, uint32_t size, uint32_t ra_lo,
                                                                uint32_t ra_hi, uint32_t ur_lo, uint32_t ur_hi, uint32_t imm,
                                                                uint32_t ra, uint64_t pstate) {
  if ((flags & ACC_PRED_NEG) ? pred : !pred) return;
  DevState* S = (DevState*)pstate;
  const uint64_t addr = hoisted_address(flags, ra_lo, ra_hi, ur_lo, ur_hi, imm);
  const uint32_t t = my_thread(S);
  S->adv_mask[t] = 0;
  check_access(S, iid, flags & ~(ACC_PRED_NEG | HOIST_MASK), size, addr);
  adv_substitute(S, t, size, addr, ra);
}

// SYNCSAN_ADVERSARIAL, general form: the original load is removed (nvbit_remove_orig) and done here instead, so its
// destination registers can be written directly. A word whose load is not ordered after the word's last write gets the
// value that write replaced (adversarial = 1); every other word, and every word under the control (adversarial = 2),
// gets what memory holds now. The load is done as a volatile (strong, relaxed) load, which returns a value the
// original load could also have returned. dst: the first destination register; size: 4, 8 or 16 bytes.
extern "C" __device__ __noinline__ void syncsan_load_emul(int pred, uint32_t iid, uint32_t flags, uint32_t size, uint64_t addr,
                                                          uint32_t dst, uint64_t pstate) {
  if (!pred) return;
  DevState* S = (DevState*)pstate;
  const uint32_t t = my_thread(S);
  S->adv_mask[t] = 0;
  check_access(S, iid, flags, size, addr);
  const uint32_t m = S->adversarial == 1 ? S->adv_mask[t] : 0;
  for (uint32_t w = 0; w < size / 4; ++w) {
    const uint32_t v = (m >> w) & 1 ? S->adv_old[t * 4 + w] : *(volatile const uint32_t*)(addr + 4ull * w);
    nvbit_write_reg(dst + w, (int32_t)v);
  }
  if (m) atomicAdd(S->adv_count, 1u);
  else if (S->adversarial == 2 && S->adv_mask[t]) atomicAdd(S->adv_count, 1u);   // control: loads that would have been changed
}
