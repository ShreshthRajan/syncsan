// One- and two-byte accesses (Dec 28): two accesses of different warps race iff they share a byte, whatever their widths. Every
// width and offset pair in one word, global (two blocks, two warps of a block) and shared, and each with a barrier between.
// Before, any access under 4 bytes was skipped, which hid llm.c #522 (a bf16 load against a 16-byte store).
//   g++ -O2 -std=c++14 -w -o subword tests/subword.cpp && ./subword
#include "grid_fixture.h"
#include <cstdio>
#include <vector>
namespace {
struct Acc { unsigned off, size; };
std::vector<SmShadow> smem(1u << 12);
unsigned run(bool shared, unsigned b2, unsigned t2, bool barrier, unsigned f1, Acc a, unsigned f2, Acc c, const Acc* first = nullptr) {
  Grid g(2, 24);
  std::fill(smem.begin(), smem.end(), SmShadow{});
  g.s.sm_shadow = smem.data(); g.s.sm_shadow_bits = 12;
  alignas(16) static uint64_t cell[4];
  const uint64_t base = shared ? 64 : (uint64_t)cell;
  const unsigned sp = shared ? ACC_SHARED : 0;
  auto go = [&](unsigned b, unsigned t, unsigned iid, unsigned f, Acc x) { g.lane(b, t); syncsan_mem(1, iid, f | sp, x.size, base + x.off, uint64_t(&g.s)); settle_load(&g.s); };
  if (first) go(0, 0, 5, f1, *first);
  go(0, 0, 1, f1, a);
  if (barrier) g.barrier(0, 2);
  go(b2, t2, 2, f2, c);
  assert(!g.dropped && !g.lost);
  for (unsigned i = 0; i < g.count; ++i) assert(g.reports[i].iid_prev == (first ? 5 : 1) && g.reports[i].iid_cur == 2);
  return g.count;
}
}
int main() {
  std::vector<Acc> all{{0, 4}, {0, 2}, {2, 2}, {0, 1}, {1, 1}, {2, 1}, {3, 1}, {0, 16}};
  unsigned pairs = 0, racy = 0;
  struct { bool shared; unsigned b, t; } where[] = {{false, 1, 0}, {false, 0, 32}, {true, 0, 32}};
  for (auto w : where) for (Acc a : all) for (Acc c : all) for (unsigned k = 0; k < 3; ++k) {
    const unsigned f1 = k == 2 ? 0 : ACC_WRITE, f2 = k == 0 ? 0 : ACC_WRITE;
    const bool meet = a.off < c.off + c.size && c.off < a.off + a.size;
    assert((run(w.shared, w.b, w.t, false, f1, a, f2, c) == 1) == meet);   // one instruction pair, one report
    if (!w.b) assert(run(w.shared, w.b, w.t, true, f1, a, f2, c) == 0);
    ++pairs; racy += meet;
  }
  // a warp touches both halves of a word, then another warp the first or the second one: the record stands for both
  for (auto w : where) for (unsigned k = 0; k < 3; ++k) for (unsigned o : {0u, 2u}) {
    const unsigned f1 = k == 2 ? 0 : ACC_WRITE, f2 = k == 0 ? 0 : ACC_WRITE;
    const Acc lo{0, 2}; assert(run(w.shared, w.b, w.t, false, f1, {2, 2}, f2, {o, 2}, &lo) == 1);
  }
  std::printf("subword: %u pairs, %u racy, each judged by the bytes they share\n", pairs, racy);
}
