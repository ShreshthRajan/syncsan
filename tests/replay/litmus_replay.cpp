// Runs any PTX litmus file of this repository (Dartagnan's syntax) through syncsan's production device callbacks
// (inject_funcs.cu, unchanged) under many interleavings, and prints in how many of them syncsan reports a race.
//
//   litmus_replay [--schedules N] [--space shared|global] [--tick US] [--split] [--blocks] [--preempt N] [--trace SEED] FILE.litmus...
//
// One line per file: test, space, schedules completed, schedules with a report, schedules stuck, distinct pairs, first pair.
//
// Unlike unit_shapes.cpp, nothing is transcribed by hand: the program text Dartagnan checked is what runs, with its
// registers, branches and spin loops. Execution is sequentially consistent, one lane at a time; there are no weak
// outcomes, no time and no parallel lanes, so this checks the detector's logic and says nothing about hardware.
//
// Placement: every litmus thread is lane 0 of a warp of its own, so every cross-thread pair is one syncsan checks.
// (On the device syncsan does not check two lanes of one warp: a race between those is outside this replay.)
// Instructions become the sm_90 callback sequences of unit_shapes.cpp's table; .cta fences and releases are FENCE_CTA,
// an acquire.cta load is a bare CTA-scoped strong load, .sys is as .gpu. `bar.cta.sync k` is one full-block barrier.
// Space: litmus tests have none. global: every location is global memory. shared: a location touched by one block only,
// and by no .gpu/.sys access, is shared memory (the default).
// Schedules: a third uniformly random, a third by random thread priorities that change at random points (deep, one-sided
// orders), a third round-robin with random stalls. Seeds are fixed, so the output is reproducible.
// Time: each step advances the tool's clock by --tick microseconds (default 0: everything falls inside the 20 us window in
// which syncsan cannot tell whether a load came before or after a release; above 20 every such order is known).
// --split: a callback and the access it stands before are separate steps, as on the device, so other threads can run between a
// load's check and the load.
// --preempt N: threads run at once, as on the device. Each is a fiber that can be switched away from inside a callback, at every
// atomic, fence and wait of the detector's own code, with chance 1/N, as well as between steps; each warp enters and leaves a
// block barrier with callbacks of its own. Implies --split. The schedule options above do not apply.
// --blocks: block-level clocks, as in launches of more than WO_MAX_BLOCKS (320) blocks.
// SYNCSAN_FLAGDBG and SYNCSAN_ACQ_SLACK_US are read as on the device.
// --trace SEED prints that schedule's steps to stderr.
#include "grid_fixture.h"
#include "simt.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <functional>
#include <sys/mman.h>
#include "fiber.h"

namespace {
// One Grid per test, restored to its state at construction before each schedule. The two large tables (all zero at the
// start) are private mappings whose touched pages are dropped, the rest is copied back.
bool g_blocks = false;
struct Fixture {
  Grid g; DevState s0; std::vector<std::function<void()>> restore; std::vector<std::pair<void*, size_t>> big; std::vector<SmShadow> smem;
  explicit Fixture(unsigned blocks) : g(blocks, unsigned(std::getenv("SYNCSAN_FLAGDBG") ? std::atoi(std::getenv("SYNCSAN_FLAGDBG")) : 0), !g_blocks), smem(1u << 12) {
    if (const char* k = std::getenv("SYNCSAN_ACQ_SLACK_US")) g.s.acq_slack = unsigned(std::atoi(k));
    g.s.sm_shadow = smem.data(); g.s.sm_shadow_bits = 12;
    keep(g.shadow); keep(g.reports); keep(g.pending); keep(g.keys); keep(g.pairs); keep(g.pobs); keep(g.open); keep(g.over);
    keep(g.fcur); keep(g.fver); keep(g.fbusy); keep(g.fmine); keep(g.pfv); keep(g.ofv); keep(g.vc); keep(g.epoch);
    keep(g.sc); keep(g.pool); keep(g.pn); keep(g.vt); keep(g.fenced); keep(g.wf); keep(g.once); keep(g.joined); keep(g.ver); keep(g.wr);
    keep(g.wb); keep(g.wm); keep(g.cov); keep(g.snap); keep(g.returned); keep(g.local); keep(g.bar); keep(g.flags); keep(g.agent); keep(smem);
    map(g.s.sync, g.sync); map(g.s.wpages, g.pages);
    s0 = g.s;
  }
  ~Fixture() { for (auto& b : big) munmap(b.first, b.second); }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;
  template <class T> void keep(std::vector<T>& v) {
    std::vector<T> copy = v; std::vector<T>* p = &v;
    restore.push_back([p, copy] { std::copy(copy.begin(), copy.end(), p->begin()); });
  }
  template <class T> void map(T*& field, std::vector<T>& v) {
    const size_t n = v.size() * sizeof(T);
    void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(m != MAP_FAILED);
    field = static_cast<T*>(m); big.push_back({m, n});
  }
  void reset() {
    for (auto& f : restore) f();
    for (auto& b : big) { const int r = madvise(b.first, b.second, MADV_DONTNEED); assert(!r); (void)r; }
    g.s = s0; g.count = g.dropped = g.lost = g.used = g.n_over = 0;
  }
};
std::string trim(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
[[noreturn]] void bad(const std::string& f, const std::string& what) {
  std::fprintf(stderr, "%s: cannot run: %s\n", f.c_str(), what.c_str());
  std::exit(2);
}
enum class K { Mem, Fence, Bar, Branch, Goto, Add };
enum class E { Load, Store, Add, Exch, Cas, Or, And };
struct Ins {
  K k; E e = E::Load; std::string dst, var, a, b, cmp, target; std::vector<unsigned> before, after;
  unsigned flags = 0, iid = 0; size_t to = 0; bool narrow = false; std::string text;
};
struct Thread { unsigned block = 0, warp = 0, lane = 0; std::vector<Ins> code; std::map<std::string, size_t> labels; std::map<std::string, long> init; };
struct Test { std::string name; std::vector<Thread> th; std::map<std::string, long> mem; std::vector<std::string> iids{""}; };

std::vector<std::string> split(const std::string& s, const std::string& seps) {
  std::vector<std::string> out; std::string cur;
  for (char c : s) if (seps.find(c) == std::string::npos) cur += c; else if (!cur.empty()) { out.push_back(cur); cur.clear(); }
  if (!cur.empty()) out.push_back(cur);
  return out;
}
bool is_reg(const std::string& s) { return s.size() > 1 && s[0] == 'r' && std::isdigit(static_cast<unsigned char>(s[1])); }

Ins parse(const std::string& f, const std::string& text) {
  Ins in; in.text = text;
  const size_t sp = text.find(' ');
  const std::string op = text.substr(0, sp);
  const std::vector<std::string> p = split(op, "."), arg = sp == std::string::npos ? std::vector<std::string>{} : split(text.substr(sp), " ,");
  auto has = [&](const char* s) { return std::find(p.begin(), p.end(), s) != p.end(); };
  const bool cta = has("cta");
  if (p[0] == "bar") { in.k = K::Bar; in.a = arg.at(0); return in; }
  if (p[0] == "goto") { in.k = K::Goto; in.target = arg.at(0); return in; }
  if (p[0] == "beq" || p[0] == "bne" || p[0] == "blt" || p[0] == "bge") {
    in.k = K::Branch; in.cmp = p[0]; in.a = arg.at(0); in.b = arg.at(1); in.target = arg.at(2); return in;
  }
  if (op == "ld" && !arg.empty() && std::isdigit(static_cast<unsigned char>(arg.at(1)[0]))) {   // `ld r0, 1` is a register move
    in.k = K::Add; in.dst = arg.at(0); in.a = arg.at(1); in.b = "0"; return in;
  }
  if (p[0] == "add") { in.k = K::Add; in.dst = arg.at(0); in.a = arg.at(1); in.b = arg.at(2); return in; }
  if (p[0] == "fence") {
    in.k = K::Fence;
    if (cta) in.before = {FENCE_CTA};
    else in.before = {has("sc") ? unsigned(FENCE_SC) : unsigned(FENCE_MEMBAR), unsigned(FENCE_CCTL)};
    return in;
  }
  in.k = K::Mem;
  const bool rel = has("release") || has("acq_rel"), acq = has("acquire") || has("acq_rel"), weak = has("weak") || p.size() == 1;
  if (rel) in.before.push_back(cta ? unsigned(FENCE_CTA) : (FENCE_MEMBAR | FENCE_RELEASE));
  if (acq && !cta) in.after.push_back(FENCE_CCTL);
  if (!weak) in.flags |= ACC_STRONG | (cta ? unsigned(ACC_CTA) : 0u);
  in.narrow = weak || cta;
  if (p[0] == "ld") { in.dst = arg.at(0); in.var = arg.at(1); return in; }
  in.flags |= ACC_WRITE;
  if (p[0] == "st") { in.e = E::Store; in.var = arg.at(0); in.a = arg.at(1); return in; }
  if (p[0] != "atom" && p[0] != "red") bad(f, text);
  in.flags |= ACC_ATOMIC;
  size_t i = 0;
  if (p[0] == "atom") in.dst = arg.at(i++);
  in.var = arg.at(i++); in.a = arg.at(i++);
  if (i < arg.size()) in.b = arg.at(i);
  in.e = has("add") ? E::Add : has("exch") ? E::Exch : has("cas") ? E::Cas : has("or") ? E::Or : has("and") ? E::And : E::Load;
  if (in.e == E::Load) bad(f, text);
  return in;
}

Test load(const std::string& f) {
  std::ifstream is(f);
  if (!is) bad(f, "no such file");
  Test t; std::string l; enum { Head, Init, Row, Body } st = Head;
  while (std::getline(is, l)) {
    l = trim(l);
    if (st == Head) { if (l.rfind("PTX ", 0) == 0) t.name = trim(l.substr(4)); if (l == "{") st = Init; continue; }
    if (st == Init) {
      if (l == "}") { st = Row; continue; }
      for (const std::string& raw : split(l, ";")) {
        const std::string d = trim(raw);
        if (d.empty()) continue;
        const size_t eq = d.find('='), col = d.find(':');
        if (eq == std::string::npos) bad(f, d);
        const long v = std::stol(trim(d.substr(eq + 1)));
        if (col == std::string::npos) t.mem[trim(d.substr(0, eq))] = v;
        else {
          const size_t n = std::stoul(d.substr(1, col - 1));
          if (t.th.size() <= n) t.th.resize(n + 1);
          t.th[n].init[trim(d.substr(col + 1, eq - col - 1))] = v;
        }
      }
      continue;
    }
    if (l.empty() || l.back() != ';') { if (st == Body) break; continue; }
    std::vector<std::string> cell; std::string cur;
    for (char c : l.substr(0, l.size() - 1)) if (c == '|') { cell.push_back(trim(cur)); cur.clear(); } else cur += c;
    cell.push_back(trim(cur));
    if (st == Row) {
      if (t.th.size() < cell.size()) t.th.resize(cell.size());
      std::map<unsigned, unsigned> warps;
      for (size_t i = 0; i < cell.size(); ++i) {
        const size_t at = cell[i].find("@cta ");
        if (at == std::string::npos) bad(f, cell[i]);
        t.th[i].block = unsigned(std::stoul(cell[i].substr(at + 5)));
        t.th[i].warp = warps[t.th[i].block]++;
      }
      st = Body; continue;
    }
    for (size_t i = 0; i < cell.size(); ++i) {
      if (cell[i].empty()) continue;
      if (cell[i].back() == ':') { t.th[i].labels[cell[i].substr(0, cell[i].size() - 1)] = t.th[i].code.size(); continue; }
      Ins in = parse(f, cell[i]);
      if (in.k == K::Mem) {
        if (!t.mem.count(in.var)) t.mem[in.var] = 0;
        in.iid = unsigned(t.iids.size());
        t.iids.push_back("P" + std::to_string(i) + ":" + in.text);
      }
      t.th[i].code.push_back(in);
    }
  }
  if (st != Body) bad(f, "no program");
#ifdef SYNCSAN_HAS_NO_RESULT
  // an atomic whose result the thread never reads is a RED, as nvcc makes it
  for (Thread& th : t.th) for (Ins& in : th.code) if (in.k == K::Mem && (in.flags & ACC_ATOMIC)) {
    bool read = false;
    for (const Ins& o : th.code) read |= !in.dst.empty() && (o.a == in.dst || o.b == in.dst);
    if (!read) in.flags |= ACC_NO_RESULT;
  }
#endif
  for (Thread& th : t.th) for (Ins& in : th.code) if (!in.target.empty()) {
    if (!th.labels.count(in.target)) bad(f, "no label " + in.target);
    in.to = th.labels[in.target];
  }
  return t;
}

// Locations that can live in shared memory: touched by one block, never by a .gpu or .sys access.
std::set<std::string> shareable(const Test& t) {
  std::map<std::string, std::set<unsigned>> blocks; std::set<std::string> wide, out;
  for (const Thread& th : t.th) for (const Ins& in : th.code) if (in.k == K::Mem) {
    blocks[in.var].insert(th.block);
    if (!in.narrow) wide.insert(in.var);
  }
  for (auto& b : blocks) if (b.second.size() == 1 && !wide.count(b.first)) out.insert(b.first);
  return out;
}

// --lanes L: every thread becomes L lanes of its warp, each running the program on variables of its own. The copies share no
// memory, so the program races if and only if the original does; only the detector's warp-wide steps see several lanes.
Test widen(const Test& t, unsigned lanes) {
  Test o; o.name = t.name; o.iids = t.iids;
  for (unsigned l = 0; l < lanes; ++l) {
    const std::string tag = "#" + std::to_string(l);
    for (auto& m : t.mem) o.mem[m.first + tag] = m.second;
    for (const Thread& q : t.th) {
      Thread x = q; x.lane = l;
      for (Ins& in : x.code) if (in.k == K::Mem) in.var += tag;
      o.th.push_back(x);
    }
  }
  return o;
}
unsigned g_lanes = 0, g_part = 0;
unsigned g_tick = 0; int g_trace = -1; bool g_split = false;
struct Run {
  const Test& t; const std::set<std::string>& sh; Grid& g; std::map<std::string, long> mem;
  std::map<std::string, uint64_t> addr; std::vector<size_t> pc; std::vector<std::map<std::string, long>> reg; std::vector<bool> at, checked, fenced;
  std::vector<unsigned> nw;
  static unsigned blocks(const Test& t) { unsigned n = 1; for (auto& x : t.th) n = std::max(n, x.block + 1); return n; }
  Run(const Test& q, const std::set<std::string>& s, Grid& grid) : t(q), sh(s), g(grid), mem(q.mem),
      pc(q.th.size(), 0), at(q.th.size(), false), checked(q.th.size(), false), fenced(q.th.size(), false), nw(blocks(q), 0) {
    uint64_t gl = 0x10000, so = 0;
    for (auto& m : mem) { if (sh.count(m.first)) { addr[m.first] = so; so += 4; } else { addr[m.first] = gl; gl += 0x100; } }
    for (auto& x : t.th) { reg.push_back(x.init); nw[x.block] = std::max(nw[x.block], x.warp + 1); }
  }
  long val(size_t i, const std::string& s) { return is_reg(s) ? reg[i][s] : std::stol(s); }
  bool done(size_t i) const { return pc[i] == t.th[i].code.size(); }
  bool all_done() const { for (size_t i = 0; i < pc.size(); ++i) if (!done(i)) return false; return true; }
  void fence(size_t i, unsigned k) {   // lanes meet at one instruction of their thread
    const Thread& th = t.th[i]; const unsigned tid = th.warp * 32 + th.lane;
    g.lane(th.block, tid); if (simt) simt->enter(int(pc[i]) * 65536 + int(k & 0xff) + 1);
    g.fence(th.block, tid, k); if (simt) simt->leave();
  }
  // one instruction of thread i; false when it waits at a barrier
  bool step(size_t i) {
    const Thread& th = t.th[i]; const Ins& in = th.code[pc[i]];
    replay_now += g_tick;
    if (g_trace >= 0 && !(in.k == K::Bar && at[i])) std::fprintf(stderr, "P%zu %s\n", i, in.text.c_str());
    const unsigned tid = th.warp * 32 + th.lane;
    switch (in.k) {
      case K::Goto: pc[i] = in.to; return true;
      case K::Add: reg[i][in.dst] = val(i, in.a) + val(i, in.b); ++pc[i]; return true;
      case K::Branch: {
        const long a = val(i, in.a), b = val(i, in.b);
        const bool take = in.cmp == "beq" ? a == b : in.cmp == "bne" ? a != b : in.cmp == "blt" ? a < b : a >= b;
        pc[i] = take ? in.to : pc[i] + 1; return true;
      }
      case K::Fence: for (unsigned k : in.before) fence(i, k); ++pc[i]; return true;
      case K::Bar: {
        if (at[i]) return false;
        at[i] = true;
        for (size_t j = 0; j < pc.size(); ++j)
          if (t.th[j].block == th.block && !(at[j] && t.th[j].code[pc[j]].a == in.a)) return true;
        g.barrier(th.block, nw[th.block]);
        for (size_t j = 0; j < pc.size(); ++j) if (t.th[j].block == th.block) { at[j] = false; ++pc[j]; }
        return true;
      }
      case K::Mem: {
        if (!checked[i]) {
          // a release is a MEMBAR, then the access: two callbacks, and with --split two steps
          if (!in.before.empty() && !fenced[i]) {
            for (unsigned k : in.before) fence(i, k);
            if (g_split) { fenced[i] = true; return true; }
          }
          fenced[i] = false;
          g.lane(th.block, tid); if (simt) simt->enter(int(pc[i]) * 65536 + 50);
          g.mem(th.block, tid, in.iid, in.flags | (sh.count(in.var) ? unsigned(ACC_SHARED) : 0u), addr[in.var]);
          if (simt) simt->leave();
          if (g_split) { checked[i] = true; return true; }
        }
        checked[i] = false;
        long& m = mem[in.var]; const long old = m;
        switch (in.e) {
          case E::Load: break;
          case E::Store: case E::Exch: m = val(i, in.a); break;
          case E::Add: m += val(i, in.a); break;
          case E::Cas: if (m == val(i, in.a)) m = val(i, in.b); break;
          case E::Or: m |= val(i, in.a); break;
          case E::And: m &= val(i, in.a); break;
        }
        if (!in.dst.empty()) reg[i][in.dst] = old;
        for (unsigned k : in.after) fence(i, k);
        ++pc[i]; return true;
      }
    }
    return false;
  }
  // --- preemptive runs
  struct Fiber { FiberContext ctx; std::vector<char> stack; bool over = false; unsigned tid = 0; int block = 0; };
  std::vector<Fiber> fib; FiberContext sched; size_t cur = 0; std::mt19937* prng = nullptr; unsigned chance = 0;
  std::vector<unsigned> arrived, generation, members;
  static Run* self; std::unique_ptr<Simt> simt;
  void yield() {
    Fiber& f = fib[cur]; f.tid = replay_tid; f.block = replay_block;
    fiber_switch(f.ctx, sched);
    replay_tid = f.tid; replay_block = f.block;
  }
  void maybe() { if ((*prng)() % chance == 0) yield(); }
  void body(size_t i) {
    const Thread& th = t.th[i]; const unsigned tid = th.warp * 32 + th.lane;
    g.lane(th.block, tid); if (simt) simt->start();
    while (!done(i)) {
      const Ins& in = th.code[pc[i]];
      if (in.k == K::Bar) {
        const unsigned b = th.block, id = 0, gen = generation[b];
        if (g_trace >= 0) std::fprintf(stderr, "P%zu %s\n", i, in.text.c_str());
        g.lane(b, tid); if (simt) simt->enter(int(pc[i]) * 65536 + 100);
        syncsan_bar_pre(1, 0, id, uint64_t(&g.s)); if (simt) simt->leave();
        if (++arrived[b] == members[b]) { arrived[b] = 0; ++generation[b]; }
        if (simt) simt->waiting(true);
        while (generation[b] == gen) yield();
        if (simt) simt->waiting(false);
        g.lane(b, tid); if (simt) simt->enter(int(pc[i]) * 65536 + 101);
        syncsan_bar_post(1, id, uint64_t(&g.s)); if (simt) simt->leave();
        ++pc[i];
      } else step(i);
      maybe();
    }
    g.lane(th.block, tid); if (simt) simt->enter(1 << 30);
    g.exit(th.block, tid); if (simt) { simt->leave(); simt->stop(); }
    fib[i].over = true;
    yield();
  }
  static void enter() { self->body(self->cur); }
  bool run_preempt(std::mt19937& rng, unsigned n) {
    self = this; prng = &rng; chance = n; fib.resize(pc.size());
    arrived.assign(nw.size(), 0); generation.assign(nw.size(), 0); members.assign(nw.size(), 0);
    for (auto& x : t.th) ++members[x.block];
    for (Fiber& f : fib) {
      f.stack.resize(256 * 1024); fiber_make(f.ctx, f.stack, enter);
    }
    replay_atomic = [](const void*, bool) { self->maybe(); };
    replay_fence = [] { self->maybe(); };
    replay_wait = [](const void*) { self->yield(); };
    if (g_lanes) { simt.reset(new Simt(unsigned(nw.size()) * 32, [] { self->yield(); }, &rng, g_part, 3000)); replay_lanes = simt.get(); }
    // now and then a thread is held back for a long time, so that one-sided orders come up as well
    std::vector<unsigned> held(fib.size(), 0);
    bool all = false;
    for (unsigned sw = 0; sw < 200000 * (g_lanes ? 4 * g_lanes : 1) && !all; ++sw) {
      cur = rng() % fib.size();
      if (rng() % 64 == 0) held[rng() % held.size()] = rng() % 400;
      if (held[cur]) { --held[cur]; continue; }
      if (simt && simt->idle(unsigned(t.th[cur].block), t.th[cur].warp * 32 + t.th[cur].lane)) continue;
      if (!fib[cur].over) fiber_switch(sched, fib[cur].ctx);
      all = true;
      for (Fiber& f : fib) all &= f.over;
    }
    replay_atomic = nullptr; replay_fence = nullptr; replay_wait = nullptr; replay_lanes = nullptr;
    return all;
  }
  // true when every thread finished
  bool run(std::mt19937& rng, unsigned policy) {
    const size_t n = pc.size();
    auto pick = [&](size_t m) { return size_t(rng() % m); };
    std::vector<size_t> pri(n); for (size_t i = 0; i < n; ++i) pri[i] = i;
    std::shuffle(pri.begin(), pri.end(), rng);
    std::vector<unsigned> stall(n, 0);
    if (policy == 2) for (unsigned& s : stall) s = pick(3) ? 0 : unsigned(pick(40));
    unsigned idle = 0;
    for (unsigned steps = 0; steps < 4000 && !all_done(); ++steps) {
      size_t i = pick(n);
      if (policy == 1) {
        if (!pick(12)) std::swap(pri[pick(n)], pri[pick(n)]);
        // the first runnable thread by priority; now and then a lower one, so a spinning thread cannot starve the rest
        const size_t skip = pick(4) ? 0 : pick(n); i = n;
        for (size_t k = 0; k < n; ++k) { const size_t j = pri[(k + skip) % n]; if (!done(j) && !at[j]) { i = j; break; } }
        if (i == n) return false;
      } else if (policy == 2) {
        i = steps % n;
        if (stall[i]) { --stall[i]; continue; }
      }
      if (!done(i) && step(i)) { idle = 0; if (done(i)) g.exit(t.th[i].block, t.th[i].warp * 32); continue; }
      if (done(i) || at[i]) { if (++idle > 400) return false; } else idle = 0;
    }
    return all_done();
  }
};
Run* Run::self = nullptr;
}  // namespace

int main(int argc, char** argv) {
  unsigned schedules = 300, preempt = 0; std::string space = "shared"; std::vector<std::string> files;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--schedules") && i + 1 < argc) schedules = unsigned(std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--space") && i + 1 < argc) space = argv[++i];
    else if (!std::strcmp(argv[i], "--tick") && i + 1 < argc) g_tick = unsigned(std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--split")) g_split = true;
    else if (!std::strcmp(argv[i], "--blocks")) g_blocks = true;
    else if (!std::strcmp(argv[i], "--preempt") && i + 1 < argc) { preempt = unsigned(std::atoi(argv[++i])); g_split = true; }
    else if (!std::strcmp(argv[i], "--lanes") && i + 1 < argc) g_lanes = unsigned(std::atoi(argv[++i]));   // with --preempt
    else if (!std::strcmp(argv[i], "--part") && i + 1 < argc) g_part = unsigned(std::atoi(argv[++i]));     // lanes part at one instruction in N
    else if (!std::strcmp(argv[i], "--trace") && i + 1 < argc) g_trace = std::atoi(argv[++i]);
    else files.push_back(argv[i]);
  }
  std::puts("test\tspace\tschedules\treporting\tstuck\tpairs\tfirst_pair");
  for (const std::string& f : files) {
    const Test t = g_lanes ? widen(load(f), g_lanes) : load(f);
    std::set<std::string> sh;
    if (space != "global") sh = shareable(t);
    Fixture fx(Run::blocks(t));
    unsigned ok = 0, hit = 0, stuck = 0; std::set<std::string> pairs; std::string first;
    for (unsigned s = 0; s < schedules; ++s) {
      if (g_trace >= 0 && int(s + 1) != g_trace) continue;
      std::mt19937 rng(s + 1); replay_now = 1000;
      fx.reset();
      std::unique_ptr<Run> r(new Run(t, sh, fx.g));
      if (!(preempt ? r->run_preempt(rng, preempt) : r->run(rng, s % 3))) { ++stuck; continue; }
      if (r->g.dropped || r->g.lost) bad(f, "the detector dropped a record");
      ++ok; hit += r->g.count != 0;
      if (std::getenv("LITMUS_SEEDS") && r->g.count) std::fprintf(stderr, "%s seed %u\n", t.name.c_str(), s + 1);
      for (unsigned i = 0; i < r->g.count; ++i) {
        const RaceRecord& q = r->g.reports[i];
        const std::string p = t.iids[q.iid_prev] + " -> " + t.iids[q.iid_cur];
        if (first.empty()) first = p;
        pairs.insert(p);
      }
    }
    std::printf("%s\t%s\t%u\t%u\t%u\t%zu\t%s\n", t.name.c_str(), sh.empty() ? "global" : "shared", ok, hit, stuck, pairs.size(),
                first.empty() ? "-" : first.c_str());
  }
}
