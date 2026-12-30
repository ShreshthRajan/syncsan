// Serialized production callback fixture. The test controls one lane at a
// time and passes synthetic addresses. No register, timer or scheduler model.
#pragma once
#ifdef NDEBUG
#error The replay requires assertions
#endif
#include "replay_cuda.h"
#include "../../src/inject_funcs.cu"
#include "../../src/ptx_reader.h"

struct Replay {
  DevState s{};
  uint32_t clocks[SM_BLOCK]{}, bar[SM_BARS * SM_SLOTS]{}, flags[SM_TAB * SM_SLOTS]{};
  unsigned long long keys[SM_TAB]{}, pairs[1 << PAIR_BITS]{};
  SmShadow shared[256]{};
  unsigned long long open_load[2048]{};
  uint32_t wfenced[1024]{}, pending_n[2048]{}, epoch[64]{}, agent[64]{};
  uint32_t block_vc[4]{1, 0, 0, 1}, sc[2]{}, fenced[1024]{}, once[2048]{};
  uint64_t pending_shared[1024]{};
  uint32_t count = 0, dropped = 0, over = 0, n_over = 0;
  RaceRecord reports[8]{};
  explicit Replay(uint32_t mode) {
    replay_tid = replay_block = 0;
    s.nb = 1; s.n = 2; s.flags_on = 1; s.flag_dbg = mode;
    s.sm_vc = clocks; s.sm_bar = bar; s.sm_mbar = flags; s.sm_mbar_key = keys;
    s.sm_shadow = shared; s.sm_shadow_bits = 8;
#ifdef SYNCSAN_HAS_FLAG_OVER
    s.flag_over = &over; s.n_flag_over = &n_over;
#endif
#ifdef SYNCSAN_HAS_OPEN_LOAD
    s.open_load = open_load;
#endif
#ifdef SYNCSAN_HAS_FENCE_ONCE
    s.fence_once = once;
#endif
    s.wfenced = wfenced; s.pending_n = pending_n; s.pending_shared = pending_shared;
    s.vc = block_vc; s.sc_clock = sc; s.fenced = fenced;
    s.epoch = epoch; s.warp_agent = agent;
    s.pairs = pairs; s.records = reports; s.n_records = &count;
    s.n_sync_dropped = s.n_dropped = &dropped;
    for (unsigned i = 0; i < SM_SLOTS; ++i) sm_row(&s, 0, i)[i] = 1;
  }
  void access(unsigned tid, unsigned iid, unsigned bits, unsigned offset) {
    replay_tid = tid;
    syncsan_mem(1, iid, bits, 4, offset, uint64_t(&s));
#ifdef SYNCSAN_HAS_OPEN_LOAD
    settle_load(&s);   // these tests run a check and its access as one step: the load has run (litmus_replay --split parts them)
#endif
  }
  void fence(unsigned tid, unsigned kind = FENCE_CTA) {
    replay_tid = tid;
    syncsan_fence(1, kind, uint64_t(&s));
  }
  void barrier(unsigned id = 0) {
    for (unsigned tid : {0, 32}) { replay_tid = tid; syncsan_bar_pre(1, 0, id, uint64_t(&s)); }
    for (unsigned tid : {0, 32}) { replay_tid = tid; syncsan_bar_post(1, id, uint64_t(&s)); }
  }
  void check(unsigned n, unsigned prev = 0, unsigned cur = 0, unsigned kind = 0) {
    assert(!dropped && count == n);
    if (!n) return;
    const auto& r = reports[0];
    assert(r.ready && r.space == 1 && r.addr == 0 && r.iid_prev == prev && r.iid_cur == cur && r.kind == kind);
  }
};
