#!/bin/bash
# Build syncsan and its known-answer cases, run each case under the tool, and compare the count of RACE reports.
# Usage (on a machine with an NVIDIA GPU, after `syncsan build` or with NVBIT_ROOT set): tests/run_tests.sh [sm_80]
set -uo pipefail
cd "$(dirname "$0")/.."
NVBIT_ROOT="${NVBIT_ROOT:-${SYNCSAN_HOME:-$HOME/.cache/syncsan}/nvbit_release_x86_64}"   # where `syncsan build` puts NVBit
ARCH="${1:-sm_80}"
cmake -S src -B build -DNVBIT_ROOT="$NVBIT_ROOT" -DNVBIT_TOOL_CUDA_ARCHITECTURES="${ARCH#sm_}" > build.log 2>&1 && cmake --build build -j >> build.log 2>&1 || { tail -40 build.log; exit 1; }
nvcc -O2 -arch="$ARCH" -lineinfo -o build/race_cases tests/race_cases.cu -lcuda || exit 1
fail=0
ARCHN="${ARCH#sm_}"; ARCHN="${ARCHN%%[a-z]*}"
skipped=0
# Preserve the child exit status before counting reports. A silent preload failure,
# a timeout or an incomplete case must never satisfy a clean expectation.
run_checked() {
  local label=$1 marker=$2 rc
  shift 2
  out=$(timeout 120 env LD_PRELOAD="$PWD/build/syncsan.so" "$@" 2>&1); rc=$?
  if (( rc != 0 )) || ! grep -Eq '^syncsan: [1-9][0-9]* instrumented launches,' <<< "$out" ||
     ! grep -Fq "$marker" <<< "$out"; then
    echo "FAIL $label (exit $rc, expected an instrumented, completed case)"
    tail -20 <<< "$out"
    fail=1; return 1
  fi
  n=$(grep -c 'syncsan: RACE' <<< "$out")
  return 0
}
run_case() {
  local name=$1
  shift
  run_checked "$name" "case $name done, out[0] = " "$@" build/race_cases "$name"
}
check() {  # case expect(racy|clean) [minimum compute capability, such as 80 or 90]
  if [ -n "${3:-}" ] && [ "$ARCHN" -lt "$3" ]; then echo "SKIP $1 (needs sm_$3)"; skipped=$((skipped + 1)); return; fi
  run_case "$1" || return
  if { [ "$2" = racy ] && [ "$n" -gt 0 ]; } || { [ "$2" = clean ] && [ "$n" -eq 0 ]; }; then echo "PASS $1 ($n reports, expected $2)"
  else echo "FAIL $1 ($n reports, expected $2)"; echo "$out" | tail -20; fail=1; fi
}
check cross_warp_racy racy
check cross_warp_barrier clean
check stage_racy racy
check stage_barrier clean
check atomics_only clean
check cross_block racy
check mp_relaxed_flag racy
check mp_acquire_flag clean
check mp_volatile_fence clean
check mp_no_release racy
check data_as_flag clean
check rmw_acqrel clean
check rmw_relaxed racy
check last_block_fenced clean
check last_block_nofence racy
check grid_reset_plain clean         # Lucebox's barrier: plain reset after the last arriver's own RMW (0.10.6)
check grid_reset_noacquire racy
check smem_flag_relacq clean         # st.release.cta.shared / ld.acquire.cta.shared between two warps (0.11)
check smem_flag_norelease racy
check smem_atom64 clean              # LDS + ATOMS.CAST.SPIN: one atomic (0.11)
check cta_scope_between_blocks racy  # release.cta / acquire.cta don't reach another block (0.11)
check cta_scope_within_block clean
check bulk_store_before_wait racy 90 # sm_90: cp.async.bulk shared->global
check bulk_store_waited clean 90
check bulk_store_barrier_first racy 90
check ldgsts_racy racy 80
check ldgsts_barrier clean 80
check big_grid_racy racy             # 16,384 blocks, folded onto 8,192 slots
check big_grid_clean clean
check tma_store_before_wait racy 90 # sm_90: TMA tensor store (UTMASTG) through a decoded tensor map
check tma_store_waited clean 90
check tma_store_barrier_first racy 90
check tma_load_nowait racy 90 # TMA tensor load (UTMALDG) completed through an mbarrier
check tma_load_waited clean 90
check tma_load_hint_waited clean 90   # CUTLASS's try_wait with a suspend hint, completed on its PHASECHK slow path (DeepGEMM)
check tma_load_hint_otherbar racy 90  # the same wait on an mbarrier the copy doesn't complete on
check tma_map_rewrite_racy racy 90      # a tensor map in global memory rewritten while the TMA may still read it (DeepGEMM #343)
check tma_map_rewrite_waitread clean 90  # cp.async.bulk.wait_group.read 0 before the rewrite (the fix)
check tma_map_rewrite_mbar clean 90      # the copy's mbarrier waited on before the rewrite
check smem_racy racy                 # shared memory (v4)
check smem_barrier clean
check smem_named_barrier clean
check smem_named_barrier_racy racy
check smem_mbarrier clean 80
check smem_mbarrier_racy racy 80
check cpasync_smem_racy racy 80
check cpasync_smem_waited clean 80
check bulk_store_smem_racy racy 90
check bulk_store_smem_waited clean 90
check proxy_fence_missing racy 90 # generic writes, then a bulk store with no fence.proxy.async
check proxy_fence_present clean 90

# ld.global.nc: skipped by default; SYNCSAN_CHECK_NC=strict reports an nc load of a word written earlier in the launch
check nc_after_acquire clean
check plain_after_acquire clean
check nc_prior_launch clean
ncs() {  # case expect
  run_case "$1" SYNCSAN_CHECK_NC=strict || return
  if { [ "$2" = racy ] && [ "$n" -gt 0 ]; } || { [ "$2" = clean ] && [ "$n" -eq 0 ]; }; then echo "PASS nc-strict $1 ($n reports, expected $2)"
  else echo "FAIL nc-strict $1 ($n reports, expected $2)"; echo "$out" | tail -12; fail=1; fi
}
ncs nc_after_acquire racy
ncs plain_after_acquire clean
ncs nc_prior_launch clean
ncs mp_acquire_flag clean

# a release or acquire by one thread covers the other warps of its block only across a barrier
check spinlock_no_release racy       # the fence before the critical section does not release it
check spinlock_released clean
check rerelease_one_lane clean     # the fence acquires the release its load read, not a later one (0.11)
check rerelease_warp clean         # the same with a warp-wide second release: one release, not 32
check mp_block_barriers clean
check mp_block_no_producer_barrier racy
check mp_block_no_consumer_barrier racy

# adversarial mode: what out[0] must hold (a racing load gets the value before the write; an ordered one, the current
# value; a load after the thread's own sub-word store is left alone), and the control leaves every value current
adv() {  # case mode(1|control) expected-out0
  run_case "$1" "SYNCSAN_ADVERSARIAL=$2" || return
  got=$(sed -n 's/.*out\[0\] = \(-\{0,1\}[0-9]*\).*/\1/p' <<< "$out" | tail -1)
  if [ "$got" = "$3" ]; then echo "PASS adversarial=$2 $1 (out[0] = $got)"; else echo "FAIL adversarial=$2 $1 (out[0] = $got, expected $3)"; echo "$out" | tail -8; fail=1; fi
}
adv adv_mp_relaxed 1 0
adv adv_mp_acquire 1 1
adv adv_mp_relaxed control 1
adv adv_subword 1 30583

# global checks with shared-memory checking off (SYNCSAN_SHARED=0) and with block-level clocks (SYNCSAN_WARP_ORDER=0)
for env in SYNCSAN_SHARED=0 SYNCSAN_WARP_ORDER=0; do
  run_case mp_relaxed_flag "$env" || continue
  if [ "$n" -gt 0 ]; then echo "PASS $env mp_relaxed_flag ($n reports, expected racy)"; else echo "FAIL $env mp_relaxed_flag (0 reports, expected racy)"; fail=1; fi
done

# two kernels at once on two streams: the first is checked, the second runs unchecked, and no race is reported
nvcc -O2 -arch="$ARCH" -lineinfo -o build/concurrent_streams tests/concurrent_streams.cu || exit 1
run_checked concurrent_streams "concurrent_streams: no error" build/concurrent_streams || exit 1
if [ "$(grep -c "syncsan: RACE" <<< "$out")" = 0 ] && grep -q "runs unchecked" <<< "$out"; then echo "PASS concurrent_streams (0 reports, second kernel unchecked)"; else echo "FAIL concurrent_streams"; echo "$out" | tail -20; fail=1; fi
[ "$skipped" -gt 0 ] && echo "skipped $skipped cases this GPU cannot run"
exit $fail
