// rel_cover's promise, under preemption at every atomic and fence: once two releases of a block have both returned, the record of
// the higher value covers the accesses of both (else correct code is reported); and no record covers what no release had
// published up to then (else a race is hidden). Late releases, more than a ring of values behind, are included.
// cover_stress [seeds=300] prints how many of the checks failed.
#include "grid_fixture.h"
#include "fiber.h"
#include <random>
namespace {
constexpr unsigned WARPS = 8, LANES = 16, EACH = 6, N = WARPS * LANES;
struct Done { uint32_t k, w, s; };
Grid* g; std::mt19937 rng; FiberContext sched, ctx[N]; std::vector<char> stack[N]; bool over[N]; unsigned cur, chance, held[N];
std::vector<Done> done; unsigned long long pairs, uncovered, early, late;
void yield() { const unsigned t = replay_tid; fiber_switch(ctx[cur], sched); replay_tid = t; }
void maybe() { if (rng() % chance == 0) yield(); }
void verify(const Done& b) {
  const uint32_t* c = relcov_of(&g->s, 0, b.k);
  if (c[32] != b.k + 1) return;                         // replaced: a reader takes everything as covered
  for (const Done& a : done) if (a.k <= b.k) { ++pairs; if (c[a.w] < a.s) ++uncovered; }
  for (unsigned w = 0; w < WARPS; ++w) if (c[w] > sm_row(&g->s, 0, w)[w]) ++early;
}
void body() {
  const unsigned me = cur, w = me / LANES; replay_tid = w * 32 + me % LANES; replay_block = 0;
  for (unsigned i = 0; i < EACH; ++i) {
    const uint32_t s = atomicAdd(sm_row(&g->s, 0, w) + w, 1u) + 1;              // an access of this warp, stamped s
    const uint32_t k = atomicAdd(clock_of(&g->s, 0), 1u);                       // the fence
    if (rng() % 4 == 0) atomicAdd(clock_of(&g->s, 0), 1u);                      // a fence with no release after it
    if (rng() % 16 == 0) held[me] = rng() % 3000;
    yield();
    const uint32_t behind = *clock_of(&g->s, 0) - k; late += behind > WO_RELH;
    rel_cover(&g->s, 0, w, k);
    done.push_back({k, w, s});
    for (const Done& d : done) if (d.k >= k) verify(d);                          // this one against every finished higher one
    yield();
  }
  over[me] = true; for (;;) yield();
}
}  // namespace
int main(int argc, char** argv) {
  const unsigned seeds = argc > 1 ? unsigned(std::atoi(argv[1])) : 300; unsigned bad = 0, stuck = 0;
  for (unsigned seed = 1; seed <= seeds; ++seed) {
    Grid grid(1, 0); g = &grid; rng.seed(seed); chance = seed % 3 ? 4 : 60; done.clear();
    const unsigned long long before = uncovered + early;
    for (unsigned i = 0; i < N; ++i) { stack[i].assign(64 * 1024, 0); over[i] = false; held[i] = 0; fiber_make(ctx[i], stack[i], body); }
    replay_atomic = [](const void*, bool) { maybe(); }; replay_fence = [] { maybe(); }; replay_wait = [](const void*) { yield(); };
    unsigned long long left = N, n = 0;
    while (left && ++n < 50000000) {
      cur = rng() % N; if (over[cur]) continue;
      if (held[cur]) { --held[cur]; continue; }
      fiber_switch(sched, ctx[cur]); left -= over[cur];
    }
    replay_atomic = nullptr; replay_fence = nullptr; replay_wait = nullptr;
    stuck += left != 0; bad += uncovered + early != before;
  }
  std::printf("%u seeds, %u with a failure, %u stuck; %llu pairs of finished releases, %llu not covered, %llu covered too early, %llu late releases\n",
              seeds, bad, stuck, pairs, uncovered, early, late);
  return bad || stuck;
}
