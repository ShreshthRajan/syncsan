// Lanes of a warp as fibers that meet as a GPU's would: at an instruction, the lanes waiting at the same one run its callback
// together; inside the callback, __activemask() returns the lanes converged at that line, and the _sync operations wait for
// their mask. Convergence is the most there can be, except that a lane that has waited too long goes on with whoever is there
// (a GPU promises no convergence), and `split` lets lanes part at an instruction now and then.
#pragma once
#include "replay_cuda.h"
#include <map>
#include <random>
#include <vector>
struct Simt : ReplayLanes {
  struct Lane { int at = 0; unsigned got = 0, waited = 0; bool in = false, live = false, blocked = false; uint64_t word = 0; unsigned group = 0; unsigned* wait = nullptr; unsigned seen = 0; };
  struct Meet { unsigned here = 0, gen = 0; };
  struct Warp { unsigned stamp = 0; Lane l[32]; Lane out[32]; std::map<unsigned, Meet> meet; };
  std::vector<Warp> w; void (*yield)(); std::mt19937* rng; unsigned split, patience;
  unsigned long long calls = 0, wide = 0, parted = 0;       // callbacks, those with several lanes, lanes that stopped waiting
  Simt(unsigned warps, void (*y)(), std::mt19937* r, unsigned s, unsigned p) : w(warps), yield(y), rng(r), split(s), patience(p) {}
  Warp& me() { return w[unsigned(replay_block) * 32 + replay_tid / 32]; }
  // A scheduler may pass over a lane whose wait cannot have ended: nothing about its warp changed since it last looked.
  bool idle(unsigned b, unsigned tid) {
    Warp& x = w[b * 32 + tid / 32]; const unsigned i = tid % 32;
    for (Lane* m : {&x.l[i], &x.out[i]}) if (m->live && m->wait) return *m->wait == m->seen && ++m->waited <= patience;
    return false;
  }
  void start() { Warp& x = me(); x.out[replay_tid % 32] = Lane(); x.out[replay_tid % 32].live = true; ++x.stamp; }
  void stop() { me().out[replay_tid % 32].live = false; ++me().stamp; }
  // Wait until every lane of `among` is waiting too (or gone), then release those at the lowest place together.
  unsigned gather(Lane* s, unsigned among, int at) {
    const unsigned i = replay_tid % 32; Lane& m = s[i]; m.at = at; m.got = 0; m.waited = 0; m.blocked = true; m.in = true; unsigned& stamp = me().stamp; ++stamp;
    while (!m.got) {
      bool all = true; int low = at;
      for (unsigned l = 0; l < 32; ++l) if ((among >> l & 1) && s[l].live) {
        if (!s[l].blocked) all = false;
        else if (s[l].in && !s[l].got && s[l].at < low) low = s[l].at;
      }
      if (m.waited > patience) { all = true; low = at; ++parted; }
      if (all && (low == at || (*rng)() % 8 == 0)) {   // not always the lowest: a lane spinning there must not starve the rest
        unsigned mask = 0;
        for (unsigned l = 0; l < 32; ++l) if ((among >> l & 1) && s[l].live && s[l].in && !s[l].got && s[l].at == at) mask |= 1u << l;
        for (unsigned l = 0; l < 32; ++l) if (mask >> l & 1) { s[l].got = mask; s[l].blocked = s[l].in = false; }
        ++stamp;
      } else { m.wait = &stamp; m.seen = stamp; yield(); m.wait = nullptr; }
    }
    return m.got;
  }
  // the lanes that issue instruction `at` with the caller; every callback is run between enter and leave
  void enter(int at) {
    Warp& x = me(); const unsigned i = replay_tid % 32;
    const unsigned g = split && (*rng)() % split == 0 ? alone(x, i) : gather(x.out, 0xffffffffu, at);
    x.l[i] = Lane(); x.l[i].live = true; x.l[i].group = g; ++calls; wide += (g & (g - 1)) != 0;
    sync(g);
  }
  unsigned alone(Warp&, unsigned i) { return 1u << i; }
  void leave() { me().l[replay_tid % 32].live = false; ++me().stamp; }
  unsigned active(int line) override { Warp& x = me(); return gather(x.l, x.l[replay_tid % 32].group, line); }
  void sync(unsigned mask) override {
    Warp& x = me(); Lane& m = x.l[replay_tid % 32]; Meet& t = x.meet[mask]; const unsigned gen = t.gen;
    if (++t.here == unsigned(__builtin_popcount(mask))) { t.here = 0; ++t.gen; return; }
    m.blocked = true; ++x.stamp; m.wait = &t.gen; m.seen = gen; while (t.gen == gen) yield(); m.wait = nullptr; m.blocked = false;
  }
  // around a wait that is not a callback, such as a barrier: the other lanes need not wait for this one
  void waiting(bool on) { me().out[replay_tid % 32].blocked = on; ++me().stamp; }
  uint64_t& slot(unsigned lane) override { return me().l[lane].word; }
};
