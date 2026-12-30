// Bounded interleaving check of the shadow record protocol, one preemption.
// Callback A (block 0) is interrupted before or after each atomic it issues,
// callback B (block 1) runs to completion there, then A finishes; a plain
// write by block 2 then exposes the stored records. Every result must be
// explainable by a serial order:
//   1. each report names an access that happened (warp, instruction);
//   2. each report occurs in A;B or B;A;
//   3. the probe's reports equal those after A;B or after B;A.
// A callback that reaches a record wait is abandoned and rerun after A.
// Preemption happens only at atomics, so a gap between two plain stores is
// covered only where an atomic separates them. No GPU, one lane at a time.
#include "grid_fixture.h"
#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {
constexpr unsigned word = 0x1000, X = 0x2000;
constexpr unsigned RD = 0, WR = ACC_WRITE, SRD = ACC_STRONG, SWR = ACC_STRONG | ACC_WRITE,
                   AT = ACC_STRONG | ACC_WRITE | ACC_ATOMIC;
struct Kind { const char* name; unsigned bits; bool fence; };
const Kind kinds[] = {{"rd", RD, false}, {"wr", WR, false}, {"srd", SRD, false},
                      {"rel", SWR, true}, {"atom", AT, false}};
const Kind prefixes[] = {{"none", 0, false}, {"rd", RD, false}, {"wr", WR, false}};
using Report = std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned>;  // kind, warp/iid prev, warp/iid cur

struct Blocked {};
struct Run {
  const Kind *pre, *a, *b;
  int stop = -1;          // atomic index in A at which B runs; -1 never
  bool after = false;
  int seen = 0;
  bool blocked = false, ran_b = false;
  Grid* g = nullptr;
};
Run* cur;

void access(Grid& g, unsigned block, unsigned iid, const Kind& k) {
  if (k.fence) g.fence(block);
  g.mem(block, 0, iid, k.bits, word);
}
// Every buffer the callbacks write, so a blocked attempt can be undone exactly.
template<class F> void each_buffer(Grid& g, F f) {
  f(g.shadow); f(g.sync); f(g.reports); f(g.pending); f(g.pobs); f(g.keys); f(g.pairs);
  f(g.vc); f(g.epoch); f(g.sc); f(g.pool); f(g.pn); f(g.vt); f(g.fenced); f(g.wf); f(g.joined); f(g.ver); f(g.pages);
  f(g.wr); f(g.wb); f(g.wm); f(g.cov); f(g.local); f(g.bar); f(g.flags); f(g.agent);
}
struct Snapshot {
  std::vector<std::vector<char>> bytes;
  uint32_t count, dropped, lost, used;
  explicit Snapshot(Grid& g) : count(g.count), dropped(g.dropped), lost(g.lost), used(g.used) {
    each_buffer(g, [&](auto& v) { const char* p = reinterpret_cast<const char*>(v.data());
                                  bytes.emplace_back(p, p + v.size() * sizeof(v[0])); });
  }
  void restore(Grid& g) const {
    size_t i = 0;
    each_buffer(g, [&](auto& v) { const auto& b = bytes[i++]; if (!b.empty()) std::memcpy(static_cast<void*>(v.data()), b.data(), b.size()); });
    g.count = count; g.dropped = dropped; g.lost = lost; g.used = used;
  }
};
// A blocked B is undone, including thread state such as its pending fence, and rerun after A.
void run_b() {
  Run& r = *cur;
  replay_atomic = nullptr;
  replay_wait = [](const void*) { throw Blocked{}; };
  const Snapshot before(*r.g);
  try { access(*r.g, 1, 20, *r.b); r.ran_b = true; } catch (const Blocked&) { r.blocked = true; before.restore(*r.g); }
  replay_wait = nullptr;
}
void hook(const void*, bool after) {
  Run& r = *cur;
  if (after != r.after) return;
  if (r.seen++ != r.stop) return;
  const auto t = replay_tid; const int blk = replay_block;
  run_b();
  replay_tid = t; replay_block = blk;
}
void counter(const void*, bool after) { if (!after) ++cur->seen; }

std::vector<Report> execute(Run& r, int order) {   // order: 0 A;B, 1 B;A, 2 interrupted
  Grid g(3, 0);
  r.g = &g; cur = &r;
  g.mem(2, 0, 1, WR, X);            // an unrelated word so the tables are not empty
  if (r.pre->name != std::string("none")) access(g, 2, 5, *r.pre);
  if (order == 1) { access(g, 1, 20, *r.b); access(g, 0, 10, *r.a); }
  else if (order == 0) { access(g, 0, 10, *r.a); access(g, 1, 20, *r.b); }
  else {
    replay_atomic = hook;
    access(g, 0, 10, *r.a);
    replay_atomic = nullptr;
    if (!r.ran_b) { assert(r.blocked || r.seen <= r.stop); run_b(); assert(r.ran_b); }
  }
  g.mem(2, 0, 30, WR, word);        // probe: reports against the stored writer and reader
  assert(!g.dropped && !g.lost);
  std::vector<Report> out;
  for (unsigned i = 0; i < g.count; ++i) {
    const auto& q = g.reports[i];
    assert(q.ready && q.addr == word);
    out.emplace_back(q.kind, q.warp_prev, q.iid_prev, q.warp_cur, q.iid_cur);
  }
  return out;
}
int count_atomics(const Kind& pre, const Kind& a, const Kind& b) {
  Run r{&pre, &a, &b};
  Grid g(3, 0);
  r.g = &g; cur = &r;
  g.mem(2, 0, 1, WR, X);
  if (pre.name != std::string("none")) access(g, 2, 5, pre);
  if (a.fence) g.fence(0);
  replay_atomic = counter;
  g.mem(0, 0, 10, a.bits, word);
  replay_atomic = nullptr;
  return r.seen;
}
}  // namespace

int main(int argc, char** argv) {
  assert(argc == 1 || (argc == 2 && std::string(argv[1]) == "--historical"));
  const bool historical = argc == 2;
  const std::set<std::pair<unsigned, unsigned>> real = {{0, 10}, {32, 20}, {64, 5}, {64, 1}, {64, 30}};
  unsigned runs = 0, blocked = 0, bad_identity = 0, bad_report = 0, bad_probe = 0, cases = 0;
  for (const auto& pre : prefixes)
    for (const auto& a : kinds)
      for (const auto& b : kinds) {
        ++cases;
        Run s0{&pre, &a, &b}, s1{&pre, &a, &b};
        const auto ab = execute(s0, 0), ba = execute(s1, 1);
        auto probe = [](const std::vector<Report>& v) {
          std::vector<Report> p; for (auto& x : v) if (std::get<4>(x) == 30) p.push_back(x);
          std::sort(p.begin(), p.end()); return p; };
        std::set<Report> serial(ab.begin(), ab.end()); serial.insert(ba.begin(), ba.end());
        const int n = count_atomics(pre, a, b);
        unsigned case_bad = 0;
        for (int k = 0; k < n; ++k)
          for (bool after : {false, true}) {
            Run r{&pre, &a, &b}; r.stop = k; r.after = after;
            const auto got = execute(r, 2);
            ++runs; blocked += r.blocked;
            bool id = true, rep = true;
            for (auto& x : got) {
              id &= real.count({std::get<1>(x) % 1024, std::get<2>(x)}) && real.count({std::get<3>(x) % 1024, std::get<4>(x)});
              rep &= serial.count(x) > 0;
            }
            const bool pr = probe(got) == probe(ab) || probe(got) == probe(ba);
            bad_identity += !id; bad_report += !rep; bad_probe += !pr;
            if (!(id && rep && pr) && case_bad++ == 0)
              std::printf("violation pre=%s A=%s B=%s at atomic %d %s: identity=%d serial=%d probe=%d\n",
                          pre.name, a.name, b.name, k, after ? "after" : "before", id, rep, pr);
          }
      }
  std::printf("%u cases, %u interrupted runs, %u blocked, identity violations %u, unexplained reports %u, probe mismatches %u\n",
              cases, runs, blocked, bad_identity, bad_report, bad_probe);
  const bool clean = !bad_identity && !bad_report && !bad_probe;
  std::fflush(stdout);
  assert(historical ? !clean : clean && blocked);   // the archived source also waits, at a sync entry not yet ready
  std::puts(historical ? "PASS archived records fail serial explanation" : "PASS every interrupted run has a serial explanation");
}
