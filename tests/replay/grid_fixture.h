// Global-memory CPU fixture. Every operation uses an ordinary production
// callback. One active lane per call, logical barrier arrivals then departures.
// No device instructions, values, time, parallel lanes or scheduling model.
#pragma once
#ifdef NDEBUG
#error This fixture requires assertions
#endif
#include "replay_cuda.h"
#include "../../src/inject_funcs.cu"
#include <vector>

struct Grid {
  DevState s{};
  uint32_t count = 0, dropped = 0, lost = 0, used = 0, n_over = 0;
  std::vector<ShadowEntry> shadow;
  std::vector<SyncEntry> sync;
  std::vector<RaceRecord> reports;
  std::vector<unsigned long long> pending, keys, pairs, pobs, open;
  std::vector<uint32_t> vc, epoch, sc, pool, pn, vt, fenced, wf, joined, ver, pages;
  std::vector<uint32_t> wr, wb, wm, cov, local, bar, flags, agent, over;
  std::vector<uint32_t> snap, returned, fcur, fver, fbusy, fmine, pfv, ofv, once;
  Grid(unsigned blocks, unsigned mode, bool warp = true, unsigned bits = 10, unsigned rows = 512) {
    assert(blocks && (blocks <= WO_MAX_BLOCKS || !warp));
    replay_blocks = blocks;
    replay_tid = replay_block = 0;
    s.nb = blocks; s.n = blocks*2; s.wo = warp; s.acq_slack = 20;
    s.flags_on = 1; s.flag_dbg = mode; s.shadow_bits = bits;
    s.n_records = &count; s.n_dropped = &dropped; s.n_sync_dropped = &lost; s.pool_used = &used;
    const auto n = s.n, threads = blocks*1024;
    auto bind = [](auto*& field, auto& buf, size_t length) { buf.resize(length); field = buf.data(); };
    bind(s.shadow, shadow, 1u << s.shadow_bits);
    bind(s.sync, sync, 1u << SYNC_BITS);
    bind(s.records, reports, MAX_RECORDS);
    bind(s.pending, pending, threads*PENDING);
    bind(s.pending_n, pn, threads);
    bind(s.pending_vt, vt, threads*PENDING);
#ifdef SYNCSAN_HAS_FLAG_EXACT
    bind(s.flag_cur, fcur, blocks*SM_FLAGS*SM_SLOTS);
    bind(s.flag_ver, fver, blocks*SM_FLAGS);
    bind(s.flag_busy, fbusy, blocks*SM_FLAGS);
    bind(s.flag_mine, fmine, threads);
    bind(s.pending_fv, pfv, threads*PENDING);
    bind(s.open_fv, ofv, threads);
#endif
#ifdef SYNCSAN_HAS_FLAG_OVER
    bind(s.flag_over, over, blocks);
    s.n_flag_over = &n_over;
#endif
#ifdef SYNCSAN_HAS_OPEN_LOAD
    bind(s.open_load, open, threads);
    s.acq_slack = 2;
#endif
#ifdef SYNCSAN_HAS_PENDING_OBS
    bind(s.pending_obs, pobs, threads*PENDING);
#endif
    bind(s.fenced, fenced, threads);
    bind(s.wfenced, wf, threads);
#ifdef SYNCSAN_HAS_FENCE_ONCE
    bind(s.fence_once, once, threads*2);
#endif
    bind(s.joined_slot, joined, threads);
    bind(s.joined_ver, ver, threads);
    bind(s.sm_mbar_key, keys, blocks*SM_TAB);
    bind(s.pairs, pairs, 1u << PAIR_BITS);
    bind(s.vc, vc, n*n);
    bind(s.epoch, epoch, blocks*32);
    bind(s.sc_clock, sc, n);
    bind(s.pool, pool, size_t(n)*rows);
    s.pool_words = pool.size();
    bind(s.wpages, pages, 1u << (WPAGE_BITS-5));
    bind(s.wrow, wr, blocks*32*n);
    bind(s.wbar, wb, blocks*SM_BARS*n);
    bind(s.wmbar, wm, blocks*SM_TAB*n);
    bind(s.relcov, cov, blocks*WO_RELH*WO_COV);
#ifdef SYNCSAN_HAS_SNAP
    bind(s.snap, snap, blocks*32*(SNAP_HEAD + SM_SLOTS + n));
    bind(s.returned, returned, blocks);
#endif
    bind(s.sm_vc, local, blocks*SM_BLOCK);
    bind(s.sm_bar, bar, blocks*SM_BARS*SM_SLOTS);
    bind(s.sm_mbar, flags, blocks*SM_TAB*SM_SLOTS);
    bind(s.warp_agent, agent, blocks*32);
    for (unsigned i = 0; i < n; ++i) vc[i*(n+1)] = 1;
    for (unsigned b = 0; b < blocks; ++b)
      for (unsigned w = 0; w < SM_SLOTS; ++w) sm_row(&s, b, w)[w] = 1;
  }
  Grid(const Grid&) = delete;
  Grid& operator=(const Grid&) = delete;
  void lane(unsigned b, unsigned t) {
    assert(b < s.nb && t < 1024);
    replay_block = b; replay_tid = t;
  }
  void mem(unsigned b, unsigned t, unsigned iid, unsigned bits, uint64_t addr) {
    lane(b, t);
    syncsan_mem(1, iid, bits, 4, addr, uint64_t(&s));
  }
  void fence(unsigned b, unsigned t = 0, unsigned kind = FENCE_SC) {
    lane(b, t);
    syncsan_fence(1, kind, uint64_t(&s));
  }
  void barrier(unsigned b, unsigned nw, unsigned id = 0) {
    for (unsigned w = 0; w < nw; ++w) {
      lane(b, w*32); syncsan_bar_pre(1, 0, id, uint64_t(&s));
    }
    for (unsigned w = 0; w < nw; ++w) {
      lane(b, w*32); syncsan_bar_post(1, id, uint64_t(&s));
    }
  }
  void exit(unsigned b, unsigned t) {   // the thread ends
    lane(b, t);
#ifdef SYNCSAN_HAS_FLAG_EXACT
    syncsan_exit(1, uint64_t(&s));
#endif
  }
  void check(unsigned expected) const {
    assert(!dropped && !lost && count == expected && !replay_exchange);
    for (unsigned i = 0; i < count; ++i) assert(reports[i].ready && !reports[i].space);
  }
};
