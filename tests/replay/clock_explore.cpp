// Bounded interleaving check of a release's clock copy against an acquiring fence, one preemption.
//
// Block W writes X and releases F (release 1); its clock also carries an entry for block 0, which it
// acquired earlier through G. Block 0 loads F at time 0 and reads release 1's value. Block 1 releases F
// again at time 100, long after block 0's load (acq_slack is 20), so block 0's load cannot have read
// release 2 and its fence must join release 1's clock. Block 0 then reads X: ordered in every serial
// order, so any report on X is a false pair. Block 1 writes Z before release 2, so block 0's later read
// of Z races in every serial order: a run without that pair hid a real race. Release 2 is a plain strong
// store (its clock replaces the location's) or an atomic (its clock joins it).
//
// Two families of runs, each with one preemption at an atomic, before or after it:
//   fence-interrupted:   block 0's fence callback stops there, release 2's store callback runs whole;
//   release-interrupted: release 2's store callback stops there, block 0's fence callback runs whole.
// A callback that reaches a wait (replay_spin) is undone and rerun after the interrupted one, as the
// device wait would order it. Every interrupted run must report what both serial orders report: nothing on X, the pair on Z.
// Preemption happens only at atomics, so plain stores between two atomics stay together. One lane at a
// time, no GPU, no device values. A third family races two releases of F (block 1's interrupted, a second one
// by block W in the gap) before the fence; there each run must match one of the two serial orders. Two grids: 3 blocks with W = 2, where the whole clock (6 entries) is
// one group of the acquire's join, and 10 blocks with W = 9, where block W's entry is in the second group.
#include "grid_fixture.h"
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr unsigned X = 0x1000, F = 0x2000, G = 0x3000, Y = 0x4000, Z = 0x5000;
struct Probe { unsigned x, z; };
constexpr unsigned SRD = ACC_STRONG, SWR = ACC_STRONG | ACC_WRITE, AT = ACC_STRONG | ACC_WRITE | ACC_ATOMIC;

struct Blocked {};
template<class F> void each_buffer(Grid& g, F f) {
  f(g.shadow); f(g.sync); f(g.reports); f(g.pending); f(g.pobs); f(g.keys); f(g.pairs);
  f(g.vc); f(g.epoch); f(g.sc); f(g.pool); f(g.pn); f(g.vt); f(g.fenced); f(g.wf); f(g.joined); f(g.ver); f(g.pages);
  f(g.wr); f(g.wb); f(g.wm); f(g.cov); f(g.local); f(g.bar); f(g.flags); f(g.agent);
}
struct Snapshot {
  std::vector<std::vector<char>> bytes;
  uint32_t count, dropped, lost, used, now;
  explicit Snapshot(Grid& g) : count(g.count), dropped(g.dropped), lost(g.lost), used(g.used), now(replay_now) {
    each_buffer(g, [&](auto& v) { const char* p = reinterpret_cast<const char*>(v.data());
                                  bytes.emplace_back(p, p + v.size() * sizeof(v[0])); });
  }
  void restore(Grid& g) const {
    size_t i = 0;
    each_buffer(g, [&](auto& v) { const auto& b = bytes[i++]; if (!b.empty()) std::memcpy(static_cast<void*>(v.data()), b.data(), b.size()); });
    g.count = count; g.dropped = dropped; g.lost = lost; g.used = used; replay_now = now;
  }
};

enum Family { FenceInterrupted, ReleaseInterrupted, ReleaseVsRelease };
struct Run {
  bool atomic_release = false;
  unsigned blocks = 3, w = 2;
  Family family = FenceInterrupted;
  int stop = -1;      // atomic index in the interrupted callback at which the other runs; -1 never
  bool after = false;
  int seen = 0;
  bool blocked = false, ran_other = false;
  Grid* g = nullptr;
};
Run* cur;

void release2(Run& r) { r.g->mem(1, 0, 20, r.atomic_release ? AT : SWR, F); }
void acquire_fence(Run& r) { r.g->fence(0, 0, FENCE_MEMBAR); }
void release3(Run& r) { r.g->mem(r.w, 0, 21, r.atomic_release ? AT : SWR, F); }   // block W again, after its fence
void run_other() {
  Run& r = *cur;
  replay_atomic = nullptr;
  replay_wait = [](const void*) { throw Blocked{}; };
  const Snapshot before(*r.g);
  try {
    if (r.family == FenceInterrupted) release2(r); else if (r.family == ReleaseInterrupted) acquire_fence(r); else release3(r);
    r.ran_other = true;
  } catch (const Blocked&) { r.blocked = true; before.restore(*r.g); }
  replay_wait = nullptr;
}
void hook(const void*, bool after) {
  Run& r = *cur;
  if (after != r.after || r.seen++ != r.stop) return;
  const auto t = replay_tid; const int blk = replay_block;
  run_other();
  replay_tid = t; replay_block = blk;
}
void counter(const void*, bool after) { if (!after) ++cur->seen; }

// order: 0 fence then release 2, 1 release 2 then fence, 2 interrupted, 3 count the interrupted callback's atomics
Probe execute(Run& r, int order) {
  Grid g(r.blocks, 0);
  r.g = &g; cur = &r;
  replay_now = 0;
  const unsigned W = r.w;
  g.mem(0, 0, 1, ACC_WRITE, Y);                                     // block 0 -> block W through G
  g.fence(0, 0, FENCE_MEMBAR); g.mem(0, 0, 2, SWR, G);
  g.mem(W, 0, 3, SRD, G); g.fence(W, 0, FENCE_MEMBAR);
  g.mem(W, 0, 4, ACC_WRITE, X);                                     // release 1 of X through F
  g.fence(W, 0, FENCE_MEMBAR); g.mem(W, 0, 5, SWR, F);
  g.mem(0, 0, 6, SRD, F);                                           // block 0 reads release 1, at time 0
#ifdef SYNCSAN_HAS_OPEN_LOAD
  g.mem(0, 0, 8, 0, 0x90000);                                       // block 0 is seen again at time 0: its load has run
#endif
  g.mem(1, 0, 7, ACC_WRITE, Z);                                     // block 1's data, published only by release 2
  g.fence(1, 0, FENCE_MEMBAR);                                      // release 2's fence: no access to F
  replay_now = 100;
  if (r.family == ReleaseVsRelease) {   // release 2 and a third release by block W, then the fence
    g.fence(W, 0, FENCE_MEMBAR);
    if (order == 0) { release2(r); release3(r); }
    else if (order == 1) { release3(r); release2(r); }
    else {
      replay_atomic = order == 3 ? counter : hook;
      release2(r);
      replay_atomic = nullptr;
      if (order == 3) return {0, 0};
      if (!r.ran_other) { assert(r.blocked || r.seen <= r.stop); run_other(); assert(r.ran_other); }
    }
    acquire_fence(r);
  }
  else if (order == 0) { acquire_fence(r); release2(r); }
  else if (order == 1) { release2(r); acquire_fence(r); }
  else {
    replay_atomic = order == 3 ? counter : hook;
    if (r.family == FenceInterrupted) acquire_fence(r); else release2(r);
    replay_atomic = nullptr;
    if (order == 3) return {0, 0};
    if (!r.ran_other) { assert(r.blocked || r.seen <= r.stop); run_other(); assert(r.ran_other); }
  }
  const uint32_t before = g.count;
  g.mem(0, 0, 30, 0, X);                                            // probe: ordered after X's write in every serial order
  g.mem(0, 0, 31, 0, Z);                                            // probe: unordered with Z's write in every serial order
  assert(!g.dropped && !g.lost);
  Probe p{0, 0};
  for (unsigned i = before; i < g.count; ++i) { p.x += g.reports[i].addr == X; p.z += g.reports[i].addr == Z; }
  return p;
}
}  // namespace

int main(int argc, char** argv) {
  assert(argc == 1 || (argc == 2 && std::string(argv[1]) == "--historical"));
  const bool historical = argc == 2;
  unsigned runs = 0, blocked = 0, bad = 0, hidden = 0;
  const unsigned grids[2][2] = {{3, 2}, {10, 9}};
  for (const auto& gw : grids)
  for (bool atomic_release : {false, true})
    for (Family family : {FenceInterrupted, ReleaseInterrupted}) {
      Run s0, s1; s0.atomic_release = s1.atomic_release = atomic_release;
      s0.blocks = s1.blocks = gw[0]; s0.w = s1.w = gw[1];
      const Probe a = execute(s0, 0), b = execute(s1, 1);
      std::printf("%u blocks, %s release: serial fence;release X=%u Z=%u, release;fence X=%u Z=%u\n", gw[0],
                  atomic_release ? "atomic" : "plain", a.x, a.z, b.x, b.z);
      assert(a.x == 0 && b.x == 0 && a.z == 1 && b.z == 1);   // built so that both serial orders agree
      Run c; c.atomic_release = atomic_release; c.family = family; c.blocks = gw[0]; c.w = gw[1];
      execute(c, 3);
      const int n = c.seen;
      unsigned fam_bad = 0, fam_runs = 0, fam_hidden = 0;
      for (int k = 0; k < n; ++k)
        for (bool after : {false, true}) {
          Run r; r.atomic_release = atomic_release; r.family = family; r.stop = k; r.after = after; r.blocks = gw[0]; r.w = gw[1];
          const Probe got = execute(r, 2);
          ++runs; ++fam_runs; blocked += r.blocked;
          if (got.x || got.z != 1) {
            if (!fam_bad && !fam_hidden)
              std::printf("violation %u blocks, %s release, %s at atomic %d %s: %u reports on X, %u on Z\n", gw[0],
                          atomic_release ? "atomic" : "plain",
                          family == FenceInterrupted ? "fence interrupted" : "release interrupted", k, after ? "after" : "before",
                          got.x, got.z);
            bad += got.x > 0; fam_bad += got.x > 0; hidden += got.z != 1; fam_hidden += got.z != 1;
          }
        }
      std::printf("%u blocks, %s release, %s: %d atomics, %u runs, %u with a false pair on X, %u missing the pair on Z\n",
                  gw[0], atomic_release ? "atomic" : "plain", family == FenceInterrupted ? "fence interrupted" : "release interrupted",
                  n, fam_runs, fam_bad, fam_hidden);
    }
  // Two releases of F racing (block 1's interrupted at each atomic, block W's whole in the gap), then block 0's fence.
  // Here the serial orders differ from each other, so each interrupted run must match one of them.
  unsigned rvr_runs = 0, rvr_bad = 0;
  for (const auto& gw : grids)
    for (bool atomic_release : {false, true}) {
      Run s0, s1; s0.family = s1.family = ReleaseVsRelease;
      s0.atomic_release = s1.atomic_release = atomic_release; s0.blocks = s1.blocks = gw[0]; s0.w = s1.w = gw[1];
      const Probe a = execute(s0, 0), b = execute(s1, 1);
      Run c = s0; execute(c, 3);
      const int n = c.seen;
      unsigned fam_bad = 0, fam_runs = 0;
      for (int k = 0; k < n; ++k)
        for (bool after : {false, true}) {
          Run r = s0; r.stop = k; r.after = after; r.seen = 0;
          const Probe got = execute(r, 2);
          ++runs; ++rvr_runs; ++fam_runs; blocked += r.blocked;
          const bool ok = (got.x == a.x && got.z == a.z) || (got.x == b.x && got.z == b.z);
          if (!ok && !fam_bad++)
            std::printf("violation %u blocks, %s releases racing at atomic %d %s: X=%u Z=%u\n", gw[0],
                        atomic_release ? "atomic" : "plain", k, after ? "after" : "before", got.x, got.z);
          rvr_bad += !ok;
        }
      std::printf("%u blocks, %s releases racing: serial R2;R3 X=%u Z=%u, R3;R2 X=%u Z=%u; %d atomics, %u runs, %u match neither\n",
                  gw[0], atomic_release ? "atomic" : "plain", a.x, a.z, b.x, b.z, n, fam_runs, fam_bad);
    }
  bad += rvr_bad;
  std::printf("%u interrupted runs, %u blocked, %u with a false pair, %u missing a real one\n", runs, blocked, bad, hidden);
  std::fflush(stdout);
  assert(historical ? bad + hidden > 0 : bad + hidden == 0);
  std::puts(historical ? "PASS archived clock copy gives false pairs under overlap"
                       : "PASS every interrupted run reports what both serial orders report");
}
