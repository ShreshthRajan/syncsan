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
#include "utils/utils.h"
#include "nvbit_reg_rw.h"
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
  uint32_t tx, ty, tz, nx, ny;
  asm("mov.u32 %0, %%tid.x;" : "=r"(tx)); asm("mov.u32 %0, %%tid.y;" : "=r"(ty)); asm("mov.u32 %0, %%tid.z;" : "=r"(tz));
  asm("mov.u32 %0, %%ntid.x;" : "=r"(nx)); asm("mov.u32 %0, %%ntid.y;" : "=r"(ny));
  return tx + nx * (ty + ny * tz);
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
// Warp R of block b published block clock value k. Coverage is cumulative over the block's releases (an approximation
// that can hide a race); when the previous release's record was overwritten, every warp counts as covered.
__device__ void rel_cover(const DevState* S, uint32_t b, uint32_t R, uint32_t k) {
  uint32_t* c = relcov_of(S, b, k);
  if (*(volatile uint32_t*)(c + 32) != k + 1) {
    // carry over the nearest earlier release's coverage (clock values without a release, such as fences with none after
    // them, leave gaps); with none in the ring: nothing covered if the ring reaches back to the start, else all covered
    const uint32_t* p = nullptr;
    for (uint32_t j = 1; j < WO_RELH && j < k; ++j) {
      const uint32_t* q = relcov_of(S, b, k - j);
      if (*(volatile const uint32_t*)(q + 32) == k - j + 1) { p = q; break; }
    }
    const bool fresh = !p && k <= WO_RELH;
    for (uint32_t w = 0; w < 32; ++w) c[w] = p ? *(volatile const uint32_t*)(p + w) : fresh ? 0u : 0xFFFFFFFFu;
    __threadfence();
    *(volatile uint32_t*)(c + 32) = k + 1;
  }
  const uint32_t* r = sm_row(S, b, R);
  for (uint32_t w = 0; w < 32; ++w) atomicMax(c + w, *(volatile const uint32_t*)(r + w));
}

// Join src into dst entrywise, by the lanes in `lanes` working together (each takes every 32nd entry).
__device__ void join(const DevState* S, uint32_t* dst, const uint32_t* src, unsigned lanes) {
  const uint32_t lane = get_laneid(), rank = __popc(lanes & ((1u << lane) - 1)), width = __popc(lanes);
  for (uint32_t i = rank; i < S->n; i += width) { const uint32_t v = *(volatile const uint32_t*)(src + i); if (v) atomicMax(dst + i, v); }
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
    if (k == key) { while (!e->ready) {} return e; }
    if (k == 0) return nullptr;
  }
  if (create) atomicAdd(S->n_sync_dropped, 1u);
  return nullptr;
}

__device__ __forceinline__ uint32_t* clock_at(const DevState* S, const SyncEntry* e) {
  return (!e || e->slot == NO_SLOT) ? nullptr : S->pool + (size_t)e->slot * S->n;
}
__device__ __forceinline__ uint32_t now_us() {   // globaltimer in units of 1.024 us
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return (uint32_t)(t >> 10);
}

// Same block: another warp's access is ordered only by a barrier in between (a different epoch). Another block: by an
// edge that brought its clock into this block's row.
__device__ __forceinline__ bool ordered(const DevState* S, unsigned long long prev, uint32_t prev_s, uint32_t block, uint32_t wib,
                                        uint32_t epoch) {
  const uint32_t pb = p_block(prev);
  if (pb == block) {
    if (p_wib(prev) == wib) return true;
    // warps of one block: by the shared clocks (full and named barriers, mbarriers) when they are on, else barrier epochs
    if (S->wo && block < S->nb && prev_s) return *(volatile const uint32_t*)(sm_row(S, block, wib) + p_wib(prev)) >= prev_s;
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
__device__ void flag_acquire(DevState* S, uint32_t b, uint32_t w, uint32_t key);
// A flag's key in its block's table: a shared location by its offset (below 2^24), a global one by a hash of its word.
__device__ __forceinline__ uint32_t gkey(uint64_t addr) { return 0x80000000u | (uint32_t)(((addr >> 2) * 0x9E3779B97F4A7C15ull) >> 33); }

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

extern "C" __device__ __noinline__ void syncsan_fence(int pred, uint32_t kind, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
  if (kind & FENCE_NEG_GUARD) { pred = !pred; kind &= ~FENCE_NEG_GUARD; }
  if (!pred) return;
  const uint32_t t = my_thread(S);
  if (kind != FENCE_CCTL && S->sm_vc && S->flags_on) {
    // Among the warps of the block (flag clocks): the thread's next strong store, shared store or atomic releases what
    // the warp did before this fence. The release publishes the warp's own clock as it is at the release, so what the
    // warp did between the fence and the store counts as released too (an approximation that can hide a race; ticking
    // the warp's clock here made puzzle 7's correct grid barrier report a pair, cause not yet found: SYNCSAN_FLAGDBG=8
    // turns the tick back on).
    const unsigned lanes = __activemask();
    const int lead = __ffs(lanes) - 1;
    const uint32_t b = linear_cta(S), w = linear_tid() >> 5;
    uint32_t v = 0;
    if ((int)get_laneid() == lead) v = (S->flag_dbg & 8) ? atomicAdd(sm_row(S, b, w) + w, 1u) : 0xFFFFFFFEu;
    v = __shfl_sync(lanes, v, lead);
    S->wfenced[t] = v + 1;
  }
  if (kind == FENCE_CTA) {   // nothing between blocks; strong loads before it acquire for this block's warps only
    const uint32_t np = S->pending_n[t];
    if (np) {
      S->pending_n[t] = 0;
      for (uint32_t k = 0; k < (np < PENDING ? np : PENDING); ++k)
        flag_acquire(S, linear_cta(S), linear_tid() >> 5, gkey((S->pending[(size_t)t * PENDING + k] - 1) << 2));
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
    if (S->wo && get_laneid() == (unsigned)(__ffs(lanes) - 1)) rel_cover(S, b, wib, *(volatile uint32_t*)(mine + b));
    join(S, S->sc_clock, mine, lanes);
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
    S->fenced[t] = k + 1;
#ifdef SYNCSAN_DEBUG
    if (S->flag_dbg & 32) printf("syncsan-dbg: fence kind %u block %u thread %u -> fenced %u\n", kind, b, linear_tid(), k + 1);
#endif
  }
  const uint32_t np = S->pending_n[t];
  if (np) {                                             // strong loads before this fence: each was an acquire
    S->pending_n[t] = 0;
    uint32_t* mine = clock_of(S, linear_cta(S));
    for (uint32_t k = 0; k < (np < PENDING ? np : PENDING); ++k) {
      const unsigned long long pw = S->pending[(size_t)t * PENDING + k];
      flag_acquire(S, linear_cta(S), linear_tid() >> 5, gkey((pw - 1) << 2));   // a release by a warp of this block
      SyncEntry* e = sync_entry(S, pw - 1, false);
      const uint32_t* c = clock_at(S, e);
      if (!c) continue;
      const uint32_t ver = e->version;                // read before joining: a release during the join bumps it again
      // The acquire synchronizes with the release whose write the load read, not with whatever the location holds now
      // (Haining Tong's review): a release that landed between the load and this fence is not acquired. syncsan doesn't
      // see the value the load returned, only the location's version and the time when its check ran just before the
      // load; a release bumps the version and stamps its time just before its store. So when the location's last
      // release ran more than acq_slack after the load's check, the load can't have read it, and the fence joins the
      // clock from before that release (the location keeps one previous clock). Otherwise (no release since the load:
      // exact; the last one inside the window: the load may have read it) it joins the clock as it is now, as before.
      // With two or more releases after the load the previous clock is the latest the load could have read: the same
      // approximation as joining the location's clock at the fence was, one release earlier.
      const uint32_t vt = S->pending_vt[(size_t)t * PENDING + k];
      const uint32_t* src = c; uint32_t src_ver = ver;
      if (S->acq_slack && ((ver - vt) & 0xFFFFu) != 0u) {
        const uint32_t tl = e->t_last;
        if ((int16_t)(uint16_t)((tl & 0xFFFFu) - (vt >> 16)) > (int)S->acq_slack && e->version == ver) {
          src = c + S->n; src_ver = ver - 1;   // the clock as of version ver - 1 (what it was before that release)
        }
      }
      if (S->joined_slot[t] == e->slot + 1 && S->joined_ver[t] == src_ver) { prof(S, PROF_ACQ_SKIP); continue; }   // spin-polling: nothing new to join
      prof(S, PROF_ACQ_JOIN); prof(S, PROF_JOIN_ENTRIES, S->n);
      for (uint32_t i = 0; i < S->n; ++i) { const uint32_t v = src[i]; if (v) atomicMax(mine + i, v); }
      if (S->wo) join1(S, wrow_of(S, linear_cta(S), linear_tid() >> 5), src);   // what this warp itself has acquired
      if (src != c && e->version != ver) {            // another release overwrote the previous clock meanwhile: join now's
        for (uint32_t i = 0; i < S->n; ++i) { const uint32_t v = c[i]; if (v) atomicMax(mine + i, v); }
        if (S->wo) join1(S, wrow_of(S, linear_cta(S), linear_tid() >> 5), c);
        src_ver = ver;
      }
      S->joined_slot[t] = e->slot + 1; S->joined_ver[t] = src_ver;
    }
  }
}

__device__ void shadow_check(DevState* S, uint32_t iid, bool write, bool sync, uint32_t size, uint64_t addr, uint32_t block,
                             uint32_t wib, uint32_t epoch, uint32_t clock, uint32_t s = 0, bool own_obs = false, bool cta = false, bool nc = false);
__device__ void sm_access(DevState* S, uint32_t iid, uint32_t flags, uint32_t size, uint32_t off);

__device__ __forceinline__ void check_access(DevState* S, uint32_t iid, uint32_t flags, uint32_t size, uint64_t addr) {
  if (size < 4) {                     // sub-word accesses are not tracked; in adversarial mode a store marks the word's
    // recorded previous value as unusable, because a later load must not return a value from before this store
    if (S->adversarial && (flags & ACC_WRITE) && !(flags & ACC_SHARED) &&
        (!(flags & ACC_GENERIC) || __isGlobal((const void*)addr)))
      if (ShadowEntry* e = shadow_of(S, addr >> 2)) atomicOr(&e->flags, OLD_BAD);
    return;
  }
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
  if (sync && write && S->wfenced[t]) {                // a release for the warps of this block (flag clock)
    flag_release(S, block, wib, gkey(addr), S->wfenced[t] - 1);
    S->wfenced[t] = 0;
  }
  // ld.acquire.cta compiles to a bare LDG.E.STRONG.CTA/.SM: a CTA-scoped strong read acquires what a warp of this block
  // released through the location (relaxed.cta compiles to the same instruction, so it is given the benefit of the doubt)
  if (sync && cta && (!write || (flags & ACC_ATOMIC))) flag_acquire(S, block, wib, gkey(addr));
#ifdef SYNCSAN_DEBUG
  if ((S->flag_dbg & 32) && sync && write) printf("syncsan-dbg: strong write block %u thread %u fenced %u cta %d addr %llx\n", block, linear_tid(), S->fenced[t], (int)cta, (unsigned long long)addr);
#endif
  if (sync && write && S->fenced[t] && !cta) {         // release: the location now carries this block's clock as of the fence
    const uint32_t k = S->fenced[t] - 1;               // the block's own entry when the fence ran
    S->fenced[t] = 0;
    prof(S, PROF_REL); prof(S, PROF_JOIN_ENTRIES, S->n);
    SyncEntry* e = sync_entry(S, addr >> 2, true);
    uint32_t* c = clock_at(S, e);
    if (S->wo) rel_cover(S, block, wib, k);
    if (c) {
      // Release (Haining Tong's review): a plain strong store's release replaces the location's clock, while an atomic's
      // joins it, since a load that reads through a chain of RMWs synchronizes with every release in the chain. The
      // clock it had before is kept for an acquire whose load ran before this release (syncsan_fence).
      for (uint32_t i = 0; i < S->n; ++i) {
        const uint32_t v = i == block ? k : mine[i];
        c[S->n + i] = *(volatile uint32_t*)(c + i);
        if (flags & ACC_ATOMIC) { if (v) atomicMax(c + i, v); } else c[i] = v;
      }
      __threadfence();
      atomicAdd((unsigned int*)&e->version, 1u);
      e->t_last = now_us();                            // after the bump: a fence that sees the new version with the
      __threadfence();                                 // previous release's time only falls back to the clock now
    }
    atomicAdd(mine + block, 1u);
  }
  if (sync && (!write || (flags & ACC_ATOMIC)) && !cta) {   // an acquire if a fence follows (a newer location replaces the oldest)
    // A location already pending isn't added again: a spin loop that polls an error flag on every pass would otherwise
    // push out the loads it actually waits on (Magni's admitter polls err_code while it waits on free-ring cells).
    const unsigned long long w = (addr >> 2) + 1;
    unsigned long long* pend = S->pending + (size_t)t * PENDING;
    const uint32_t n = S->pending_n[t], live = n < PENDING ? n : PENDING;
    // the location's version and the time as this load runs (a later load of the word replaces them: it reads the same
    // write or a newer one), so the fence acquires the release this load read rather than one that came after it
    uint32_t at = n % PENDING;
    for (uint32_t k = 0; k < live; ++k) if (pend[k] == w) at = k + PENDING;
    const uint32_t tnow = now_us();
    const SyncEntry* se = S->acq_slack ? sync_entry(S, addr >> 2, false) : nullptr;
    const uint32_t ver = (se && se->slot != NO_SLOT) ? se->version : 0u;
    S->pending_vt[(size_t)t * PENDING + at % PENDING] = (tnow << 16) | (ver & 0xFFFFu);
    if (at < PENDING) { pend[at] = w; S->pending_n[t] = n + 1; }
  }
  // Lanes of a warp touching the same address are ordered among themselves (one warp): one of them checks for all.
  const unsigned peers = __match_any_sync(__activemask(), addr);
  if (get_laneid() != (unsigned)(__ffs(peers) - 1)) return;
  const uint32_t epoch = *(volatile uint32_t*)(S->epoch + my_warp(S));
  // Coherence through observation (PTX 8.9.5, causality order's second clause): a thread that read this word with a strong
  // read or an atomic (still in its pending list, i.e. since its last fence) is ordered, on this word only, after the strong
  // write it observed and the RMW chain before it, so a later plain access to the word doesn't race with those writes.
  bool own_obs = false;
  if (!sync) {
    const unsigned long long w1 = (addr >> 2) + 1;
    const unsigned long long* pend = S->pending + (size_t)t * PENDING;
    const uint32_t n = S->pending_n[t], live = n < PENDING ? n : PENDING;
    for (uint32_t k = 0; k < live; ++k) own_obs |= pend[k] == w1;
  }
  shadow_check(S, iid, write, sync, size, addr, block, wib, epoch, *(volatile uint32_t*)(mine + block), S->wo ? own_s(S, block, wib) : 0, own_obs, cta, (flags & ACC_NC) != 0);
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

__device__ void shadow_check(DevState* S, uint32_t iid, bool write, bool sync, uint32_t size, uint64_t addr, uint32_t block,
                             uint32_t wib, uint32_t epoch, uint32_t clock, uint32_t s, bool own_obs, bool cta, bool nc) {
  prof(S, PROF_MEM); prof(S, PROF_MEM_WORDS, size / 4);
  if (write) for (uint64_t pg = addr >> 12; pg <= (addr + size - 1) >> 12; ++pg) mark_written(S, pg << 12);
  const unsigned long long cur = pack(write, sync, wib, block, epoch, clock, cta);
  for (uint32_t w = 0; w < size / 4; ++w) {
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
      if (S->adversarial) { atomicAdd(&e->flags, 0x10000u); __threadfence(); e->old = *(volatile const uint32_t*)a; }
      const unsigned long long held = *(volatile unsigned long long*)&e->writer;
      if (held != cur) {
        const uint32_t prev_iid = e->writer_iid, prev_s = e->writer_s;
        const unsigned long long pw = atomicExch(&e->writer, cur); e->writer_iid = iid; e->writer_s = s;
        if ((pw & VALID) && !morally_strong(pw, cur) && !((pw & F_SYNC) && own_obs) && !ordered(S, pw, prev_s, block, wib, epoch)) { if (S->flag_dbg & 64) why_unordered(S, pw, prev_s, block, wib, epoch); report(S, a, prev_iid, iid, pw, cur, 1u); }
        __threadfence();
      } else { prof(S, PROF_SAME); e->writer_s = s; }
      if (S->adversarial) {
        const uint32_t f = *(volatile uint32_t*)&e->flags;
        atomicAnd(&e->flags, 0xFFFF0000u); atomicOr(&e->flags, (size > 255 ? 255u : size) << 8);   // OLD_BAD cleared
        (void)f; __threadfence(); atomicAdd(&e->flags, 0x10000u);
      }
      const unsigned long long pr = *(volatile unsigned long long*)&e->reader;
      if ((pr & VALID) && !morally_strong(pr, cur) && !ordered(S, pr, e->reader_s, block, wib, epoch)) { if (S->flag_dbg & 64) why_unordered(S, pr, e->reader_s, block, wib, epoch); report(S, a, e->reader_iid, iid, pr, cur, 2u); }
    } else {
      const unsigned long long held = *(volatile unsigned long long*)&e->reader;
      if (held != cur) { atomicExch(&e->reader, cur); e->reader_iid = iid; e->reader_s = s; __threadfence(); } else { prof(S, PROF_SAME); e->reader_s = s; }
      const unsigned long long pw = *(volatile unsigned long long*)&e->writer;
      if (S->watch_log && e->writer_iid == S->watch_iid && (pw & VALID)) {
        const uint32_t k = atomicAdd(S->watch_log, 1u);
        if (k < 512) {
          uint32_t* r = S->watch_log + 8 + k * 6;
          r[0] = iid; r[1] = p_block(pw); r[2] = p_clock(pw); r[3] = block;
          r[4] = *(volatile const uint32_t*)(clock_of(S, block) + p_block(pw)); r[5] = (pw & F_SYNC) ? 1 : 0;
        }
      }
      if (nc) {   // SYNCSAN_CHECK_NC=strict: any other warp's write in this launch, ordered or not
        if ((pw & VALID) && (p_block(pw) != block || p_wib(pw) != wib)) report(S, a, e->writer_iid, iid, pw, cur, 4u);
        continue;
      }
      if ((pw & VALID) && !morally_strong(pw, cur) && !((pw & F_SYNC) && own_obs) && !ordered(S, pw, e->writer_s, block, wib, epoch)) {
        if (S->flag_dbg & 64) why_unordered(S, pw, e->writer_s, block, wib, epoch);
        report(S, a, e->writer_iid, iid, pw, cur, 0u);
        if (S->adversarial && block < S->nb && w < 4) {   // a warp's own load: remember what it may legally read instead
          const uint32_t f1 = *(volatile uint32_t*)&e->flags;
          const uint32_t old = *(volatile uint32_t*)&e->old;
          __threadfence();
          const uint32_t f2 = *(volatile uint32_t*)&e->flags;
          const unsigned long long pw2 = *(volatile unsigned long long*)&e->writer;
          if ((f1 & 0x10000u) || f1 != f2 || pw2 != pw) { if (S->adv_torn) atomicAdd(S->adv_torn, 1u); }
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
  const uint64_t addr = (((uint64_t)ra_hi << 32) | ra_lo) + (((uint64_t)ur_hi << 32) | ur_lo) + (uint64_t)(int64_t)(int32_t)imm;
  check_access((DevState*)pstate, iid, flags & ~ACC_PRED_NEG, size, addr);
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

constexpr unsigned long long SM_VALID = 1ull << 63, SM_WRITE = 1ull << 62, SM_SYNC = 1ull << 61, SM_REL = 1ull << 60;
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
__device__ void sm_check(DevState* S, uint32_t iid, bool write, bool sync, uint32_t size, uint32_t off, uint32_t b, uint32_t slot,
                         uint32_t clock, bool rel = false) {
  if (!S->sm_shadow) return;   // shared clocks kept for warp-level ordering, shared accesses not checked
  const uint32_t* me = sm_row(S, b, slot);
  const unsigned long long cur = SM_VALID | (write ? SM_WRITE : 0) | ((sync || rel) ? SM_SYNC : 0) | (rel ? SM_REL : 0) |
                                 ((unsigned long long)slot << 32) | clock;
  sync = sync || rel;
  auto ordered = [&](unsigned long long p) {
    const uint32_t ps = sm_slot_of(p);
    return ps == slot || *(volatile const uint32_t*)(me + ps) >= (uint32_t)p;
  };
  for (uint32_t w = 0; w < size / 4; ++w) {
    const uint32_t o = off + 4 * w;
    SmShadow* e = sm_shadow_of(S, (((unsigned long long)b << 32) | (o >> 2)) + 1);
    if (!e) continue;
    if (write) {
      const unsigned long long held = *(volatile unsigned long long*)&e->writer;
      if (slot < 32 && S->sm_pf) e->writer_pf = *(volatile const uint32_t*)(S->sm_pf + b);   // a warp's (generic-proxy) write
      if (held != cur) {
        const uint32_t prev_iid = e->writer_iid;
        const unsigned long long pw = atomicExch(&e->writer, cur); e->writer_iid = iid;
        if ((pw & SM_VALID) && !((pw & SM_SYNC) && sync) && !ordered(pw)) sm_report(S, o, prev_iid, iid, b, pw, slot, 1u);
        __threadfence_block();
      }
      const unsigned long long pr = *(volatile unsigned long long*)&e->reader;
      // a release's earlier readers: the spinning loads of the flag, which SASS can't tell from ld.relaxed/acquire.cta
      if ((pr & SM_VALID) && !((pr & SM_SYNC) && sync) && !rel && !ordered(pr)) sm_report(S, o, e->reader_iid, iid, b, pr, slot, 2u);
    } else {
      const unsigned long long held = *(volatile unsigned long long*)&e->reader;
      if (held != cur) { atomicExch(&e->reader, cur); e->reader_iid = iid; __threadfence_block(); }
      const unsigned long long pw = *(volatile unsigned long long*)&e->writer;
      if ((pw & SM_VALID) && !((pw & SM_SYNC) && sync) && !(pw & SM_REL) && !ordered(pw)) sm_report(S, o, e->writer_iid, iid, b, pw, slot, 0u);
    }
  }
}

// A warp's own shared access (LDS / STS / ATOMS / generic to shared). Lanes of a warp on one word: one checks for all.
__device__ void sm_access(DevState* S, uint32_t iid, uint32_t flags, uint32_t size, uint32_t off) {
  const bool write = flags & ACC_WRITE, sync = flags & (ACC_STRONG | ACC_ATOMIC);
  const uint32_t b = linear_cta(S), w = linear_tid() >> 5, t = my_thread(S);
  // flag clocks: a shared store or atomic after a fence releases; a shared load or atomic acquires a release (see common.h)
  bool rel = false;
  const uint32_t wf = S->wfenced[t];
  if (write && wf) S->wfenced[t] = 0;
  const unsigned peers = __match_any_sync(__activemask(), off);
  if (get_laneid() != (unsigned)(__ffs(peers) - 1)) return;
  if (write && wf) { flag_release(S, b, w, off, wf - 1); rel = true; }
  if (!write || (flags & ACC_ATOMIC)) {
    uint32_t slot = 0;
    const uint32_t* x = S->flags_on ? flag_find(S, b, off, false, &slot) : nullptr;
    if (x) { flag_acquire(S, b, w, off); rel = true; }
  }
  sm_check(S, iid, write, sync, size, off, b, w, *(volatile uint32_t*)(sm_row(S, b, w) + w), rel);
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
  if (create) atomicAdd(S->n_sync_dropped, 1u);
  return nullptr;
}
// Warp w of block b releases through the flag `key`: what it has seen, and its own accesses up to its fence (`at`, its
// own clock then), go into the flag's clock, with what it has acquired from other blocks (warp-level ordering).
__device__ void flag_release(DevState* S, uint32_t b, uint32_t w, uint32_t key, uint32_t at) {
  if (!S->sm_vc || !S->flags_on || (S->flag_dbg & 2)) return;
  uint32_t slot = 0;
  uint32_t* x = flag_find(S, b, key, true, &slot);
  if (!x) return;
  const uint32_t* r = sm_row(S, b, w);
  for (uint32_t i = 0; i < SM_SLOTS; ++i) { const uint32_t v = (i == w && at != 0xFFFFFFFEu) ? at : *(volatile const uint32_t*)(r + i); if (v) atomicMax(x + i, v); }
  if (S->wo) join1(S, S->wmbar + (size_t)slot * S->n, wrow_of(S, b, w));
  __threadfence();
  // Ticking the warp's own clock here, so that its accesses after the release aren't covered by it, is what a vector
  // clock release does; here it made puzzle 7's correct grid barrier and a PDL repro report a pair each, through an
  // interaction with the warp-level coverage of block releases (relcov) not yet found. Until then the tick is off
  // (SYNCSAN_FLAGDBG=16 turns it on), and a warp's accesses after a flag release, up to its next barrier, count as
  // released: a race on them is missed (validation test smem_write_after_flag_release).
  if (S->flag_dbg & 16) atomicAdd(sm_row(S, b, w) + w, 1u);
}
__device__ void flag_acquire(DevState* S, uint32_t b, uint32_t w, uint32_t key) {
  if (!S->sm_vc || !S->flags_on || (S->flag_dbg & 4)) return;
  uint32_t slot = 0;
  const uint32_t* x = flag_find(S, b, key, false, &slot);
  if (!x) return;
  sm_acquire(S, b, w, x);
  if (S->wo) join1(S, wrow_of(S, b, w), S->wmbar + (size_t)slot * S->n);
}


// Before BAR.SYNC / BAR.RED / BAR.ARV id: the warp releases into the barrier's clock.
extern "C" __device__ __noinline__ void syncsan_bar_pre(int pred, uint32_t neg, uint32_t id, uint64_t pstate) {
  DevState* S = (DevState*)pstate;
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
      const unsigned long long pw = *(volatile unsigned long long*)&e->writer;
      const uint32_t ps = sm_slot_of(pw);
      if ((pw & SM_VALID) && (pw & SM_WRITE) && ps < 32 && *(volatile const uint32_t*)(me + ps) >= (uint32_t)pw &&
          *(volatile uint32_t*)&e->writer_pf == pf)
        sm_report(S, off + o, e->writer_iid, iid, b, pw, agent, 3u);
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
  const uint64_t addr = (((uint64_t)ra_hi << 32) | ra_lo) + (((uint64_t)ur_hi << 32) | ur_lo) + (uint64_t)(int64_t)(int32_t)imm;
  const uint32_t t = my_thread(S);
  S->adv_mask[t] = 0;
  check_access(S, iid, flags & ~ACC_PRED_NEG, size, addr);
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
