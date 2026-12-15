// Independent CUDA reduction of the grid handoff in FlashInfer PR 7654.
// This exercises a protocol, not the production CuTe DSL kernel or CUDA Graph replay.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__device__ __forceinline__ int acquire(int *sense) {
  int v;
  asm volatile("ld.global.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(sense) : "memory");
  return v;
}

__device__ __forceinline__ void barrier(int *count, int *sense) {
  __syncthreads();
#ifdef PUBLISH
  asm volatile("membar.gl;" ::: "memory");
#endif
  if (threadIdx.x == 0) {
    int generation = acquire(sense), arrival;
    asm volatile("atom.global.add.s32 %0, [%1], 1;" : "=r"(arrival) : "l"(count) : "memory");
    if (arrival == gridDim.x - 1) {
      asm volatile("st.global.s32 [%0], 0;" :: "l"(count) : "memory");
      asm volatile("membar.gl;" ::: "memory");
      asm volatile("fence.acq_rel.gpu; red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(sense) : "memory");
    } else {
      while (acquire(sense) == generation) {}
    }
  }
  __syncthreads();
}

__global__ void publish_probe(int *scratch, int *out, int *locks, int rounds) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int n = gridDim.x * blockDim.x;
  int peer = (i + blockDim.x) % n;
  for (int r = 0; r < rounds; ++r) {
    scratch[i] = 1 + r * n + i;
    barrier(locks, locks + 1);
    out[r * n + i] = scratch[peer];
    barrier(locks, locks + 1);
  }
}

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 2; } } while (0)

int main() {
  constexpr int blocks = 2, threads = 128, rounds = 64, n = blocks * threads;
  int *scratch, *out, *locks, state[2];
  std::vector<int> h(n * rounds);
  CUDA(cudaMalloc(&scratch, n * sizeof(int)));
  CUDA(cudaMalloc(&out, h.size() * sizeof(int)));
  CUDA(cudaMalloc(&locks, sizeof(state)));
  CUDA(cudaMemset(locks, 0, sizeof(state)));
  CUDA(cudaMemset(scratch, 0, n * sizeof(int)));
  CUDA(cudaMemset(out, 0, h.size() * sizeof(int)));
  int repeat = rounds;
  void *args[] = {&scratch, &out, &locks, &repeat};
  CUDA(cudaLaunchCooperativeKernel((void *)publish_probe, blocks, threads, args, 0, nullptr));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(h.data(), out, h.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(state, locks, sizeof(state), cudaMemcpyDeviceToHost));
  int wrong = 0;
  for (int j = 0; j < n * rounds; ++j)
    wrong += h[j] != 1 + (j / n) * n + (j + threads) % n;
  std::printf("words=%d mismatches=%d count=%d sense=%d\n", n * rounds, wrong, state[0], state[1]);
  return wrong || state[0] != 0 || state[1] != 2 * rounds;
}
