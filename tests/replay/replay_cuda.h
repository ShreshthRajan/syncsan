// Just enough CUDA for serialized callback tests. One active lane, no scheduling,
// register access, or time model. Never include this in the NVBit build.
#pragma once
#ifdef __CUDACC__
#error CPU replay must be compiled with the host compiler
#endif
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define SYNCSAN_CPU_REPLAY
#define __device__
#define __forceinline__ inline
#define __noinline__
static unsigned replay_tid;
static int replay_block;
static int replay_blocks = 2;
// The time now_us() returns, for tests that model when a release ran. Zero unless a test sets it.
static uint32_t replay_now __attribute__((unused)) = 0;
// Optional deterministic interleaving at an exchange boundary. Never replace
// the exchanged word or synthesize metadata in the shim.
static void (*replay_exchange)(const void*, bool after) = nullptr;
// A callback that would wait for another to finish its shadow record update.
// Serialized tests decide what that means; without a handler it is a hang.
static void (*replay_wait)(const void*) = nullptr;
inline void replay_spin(const void* p) {
  if (!replay_wait) { std::fprintf(stderr, "serialized replay would wait forever\n"); std::abort(); }
  replay_wait(p);
}
struct int4 { int x, y, z, w; };
inline int4 get_ctaid() { return {replay_block, 0, 0, 0}; }
inline int4 get_nctaid() { return {replay_blocks, 1, 1, 0}; }
inline unsigned get_laneid() { return replay_tid % 32; }
// Several lanes of a warp in one callback: a test that runs lanes as threads of its own (tests/simt.h) sets this, and the
// warp-wide operations below then meet the other lanes. Without it, one active lane.
struct ReplayLanes {
  virtual ~ReplayLanes() {}
  virtual unsigned active(int line) = 0;               // the lanes converged with the caller at this line
  virtual void sync(unsigned mask) = 0;                // wait until every lane of the mask is here
  virtual uint64_t& slot(unsigned lane) = 0;           // one exchange word per lane of the caller's warp
};
static ReplayLanes* replay_lanes __attribute__((unused)) = nullptr;
inline unsigned replay_active(int line) { return replay_lanes ? replay_lanes->active(line) : 1u << get_laneid(); }
#define __activemask() replay_active(__LINE__)
inline unsigned __match_any_sync(unsigned mask, uint64_t v) {
  if (!replay_lanes) return mask;
  replay_lanes->slot(get_laneid()) = v; replay_lanes->sync(mask);
  unsigned out = 0; for (unsigned l = 0; l < 32; ++l) if ((mask >> l & 1) && replay_lanes->slot(l) == v) out |= 1u << l;
  replay_lanes->sync(mask); return out;
}
inline uint32_t __shfl_sync(unsigned mask, uint32_t v, int lane) {
  if (!replay_lanes) { assert(unsigned(lane) == get_laneid()); return v; }
  assert(mask >> lane & 1);
  replay_lanes->slot(get_laneid()) = v; replay_lanes->sync(mask);
  const uint32_t out = uint32_t(replay_lanes->slot(unsigned(lane)));
  replay_lanes->sync(mask); return out;
}
inline unsigned __ballot_sync(unsigned mask, bool p) {
  if (!replay_lanes) return p ? mask : 0u;
  replay_lanes->slot(get_laneid()) = p; replay_lanes->sync(mask);
  unsigned out = 0; for (unsigned l = 0; l < 32; ++l) if ((mask >> l & 1) && replay_lanes->slot(l)) out |= 1u << l;
  replay_lanes->sync(mask); return out;
}
inline int __ffs(unsigned v) { return __builtin_ffs(v); }
inline int __ffsll(uint64_t v) { return __builtin_ffsll(v); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
// Optional preemption point at a fence, where a callback publishes one step before the next.
static void (*replay_fence)() = nullptr;
inline void __threadfence() { if (replay_fence) replay_fence(); }
inline void __threadfence_block() { if (replay_fence) replay_fence(); }
inline void __threadfence_system() {}
inline void __syncwarp(unsigned mask) { if (replay_lanes) replay_lanes->sync(mask); }
inline bool __isShared(const void*) { return false; }  // tests pass offsets and ACC_SHARED
inline bool __isGlobal(const void*) { return true; }
inline unsigned __cvta_generic_to_shared(const void*) { std::abort(); }
inline long long clock64() { std::abort(); }
inline void __nanosleep(unsigned) { std::abort(); }
inline int nvbit_read_reg(int) { std::abort(); }
inline void nvbit_write_reg(int, int) { std::abort(); }
// Optional preemption point at every atomic, before and after it. A test may
// run another callback there. Each atomic itself stays indivisible.
static void (*replay_atomic)(const void*, bool after) = nullptr;
struct ReplayAtomic {
  const void* p;
  explicit ReplayAtomic(const void* q) : p(q) { if (replay_atomic) replay_atomic(p, false); }
  ~ReplayAtomic() noexcept(false) { if (replay_atomic) replay_atomic(p, true); }
};
template<class T> T atomicAdd(T* p, T v) { ReplayAtomic at(p); T old = *p; *p += v; return old; }
template<class T> T atomicMax(T* p, T v) { ReplayAtomic at(p); T old = *p; if (v > old) *p = v; return old; }
template<class T> T atomicExch(T* p, T v) {
  if (replay_exchange) replay_exchange(p, false);
  T old;
  {
    ReplayAtomic at(p);
    old = *p;
    *p = v;
  }
  if (replay_exchange) replay_exchange(p, true);
  return old;
}
template<class T> T atomicCAS(T* p, T cmp, T v) { ReplayAtomic at(p); T old = *p; if (old == cmp) *p = v; return old; }
template<class T> T atomicAnd(T* p, T v) { ReplayAtomic at(p); T old = *p; *p &= v; return old; }
template<class T> T atomicOr(T* p, T v) { ReplayAtomic at(p); T old = *p; *p |= v; return old; }
