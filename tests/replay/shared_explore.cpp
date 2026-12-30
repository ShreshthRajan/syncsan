// The shared-shadow counterpart of record_explore.cpp: warps 0 and 1 of one
// block, one preemption at every atomic of warp 0's callback, a probe write
// by warp 2. Same three rules: real identities, serially explainable
// reports, probe reports matching A;B or B;A. One lane at a time, no GPU.
#include "flag_fixture.h"
#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {
constexpr unsigned word = 0, X = 64;
constexpr unsigned RD = ACC_SHARED, WR = ACC_SHARED | ACC_WRITE, AT = ACC_SHARED | ACC_WRITE | ACC_ATOMIC;
struct Kind { const char* name; unsigned bits; bool fence; };
const Kind kinds[] = {{"rd", RD, false}, {"wr", WR, false}, {"flag", WR, true}, {"atom", AT, false}, {"poll", RD, true}};
const Kind prefixes[] = {{"none", 0, false}, {"rd", RD, false}, {"wr", WR, false}};
using Report = std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned>;

struct Blocked {};
struct Run {
  const Kind *pre, *a, *b;
  int stop = -1;
  bool after = false;
  int seen = 0;
  bool blocked = false, ran_b = false;
  Replay* g = nullptr;
};
Run* cur;

// A "poll" is a read followed by a CTA fence (an acquire); "flag" is a fence
// then a write (a release). The fence is part of the setup, not the callback.
void access(Replay& g, unsigned tid, unsigned iid, const Kind& k) {
  if (k.fence && (k.bits & ACC_WRITE)) g.fence(tid);
  g.access(tid, iid, k.bits, word);
  if (k.fence && !(k.bits & ACC_WRITE)) g.fence(tid);
}
void run_b() {
  Run& r = *cur;
  replay_atomic = nullptr;
  replay_wait = [](const void*) { throw Blocked{}; };
  std::vector<char> before(sizeof(Replay));
  std::memcpy(before.data(), static_cast<void*>(r.g), sizeof(Replay));
  try { access(*r.g, 32, 20, *r.b); r.ran_b = true; }
  catch (const Blocked&) { r.blocked = true; std::memcpy(static_cast<void*>(r.g), before.data(), sizeof(Replay)); }
  replay_wait = nullptr;
}
void hook(const void*, bool after) {
  Run& r = *cur;
  if (after != r.after || r.seen++ != r.stop) return;
  const auto t = replay_tid;
  run_b();
  replay_tid = t;
}
void counter(const void*, bool after) { if (!after) ++cur->seen; }

void setup(Replay& g, const Kind& pre) {
  g.access(64, 1, WR, X);
  if (pre.name != std::string("none")) access(g, 64, 5, pre);
}
std::vector<Report> execute(Run& r, int order) {
  Replay g(0);
  r.g = &g; cur = &r;
  setup(g, *r.pre);
  if (order == 1) { access(g, 32, 20, *r.b); access(g, 0, 10, *r.a); }
  else if (order == 0) { access(g, 0, 10, *r.a); access(g, 32, 20, *r.b); }
  else {
    if (r.a->fence && (r.a->bits & ACC_WRITE)) g.fence(0);
    replay_atomic = hook;
    g.access(0, 10, r.a->bits, word);
    replay_atomic = nullptr;
    if (r.a->fence && !(r.a->bits & ACC_WRITE)) g.fence(0);
    if (!r.ran_b) { run_b(); assert(r.ran_b); }
  }
  g.access(64, 30, WR, word);
  assert(!g.dropped && g.count <= 8);
  std::vector<Report> out;
  for (unsigned i = 0; i < g.count; ++i) {
    const auto& q = g.reports[i];
    assert(q.ready && q.space == 1);
    if (q.addr != word) continue;
    out.emplace_back(q.kind, q.warp_prev, q.iid_prev, q.warp_cur, q.iid_cur);
  }
  return out;
}
int count_atomics(const Kind& pre, const Kind& a, const Kind& b) {
  Run r{&pre, &a, &b};
  Replay g(0);
  r.g = &g; cur = &r;
  setup(g, pre);
  if (a.fence && (a.bits & ACC_WRITE)) g.fence(0);
  replay_atomic = counter;
  g.access(0, 10, a.bits, word);
  replay_atomic = nullptr;
  return r.seen;
}
}  // namespace

int main(int argc, char** argv) {
  assert(argc == 1 || (argc == 2 && std::string(argv[1]) == "--historical"));
  const bool historical = argc == 2;
  const std::set<std::pair<unsigned, unsigned>> real = {{0, 10}, {1, 20}, {2, 5}, {2, 1}, {2, 30}};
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
              id &= real.count({std::get<1>(x) % 64, std::get<2>(x)}) && real.count({std::get<3>(x) % 64, std::get<4>(x)});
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
  std::fflush(stdout);
  const bool clean = !bad_identity && !bad_report && !bad_probe;
  assert(historical ? !clean : clean && blocked);
  std::puts(historical ? "PASS archived shared records fail serial explanation" : "PASS every interrupted shared run has a serial explanation");
}
