# DeepGEMM PR #343 under syncsan (H100): the SM90 k-grouped contiguous FP8 GEMM rewrites its A/B tensor maps in global
# memory while earlier TMA loads may still read them. Builds DeepGEMM at 54e2261 (before the fix), runs the shape the PR
# adds natively 100 times on fixed inputs, then under syncsan, then swaps in the fixed kernel (a6a9339) and repeats.
# LD_PRELOAD goes on the python process itself.
. /work/syncsan/reproduce/daytona/common.sh
O=/work/out
step "DeepGEMM build (54e2261)"
git clone -q https://github.com/deepseek-ai/DeepGEMM.git /work/dg && cd /work/dg && git fetch -q origin pull/343/head && git checkout -q 54e22612409371d6364144b69086735beb54e98b
git submodule update --init --recursive --depth 1 -q 2>&1 | tail -2
# unrelated build fix: the SM100 MQA layout header uses __nv_fp8_e4m3 without including it
sed -i '0,/#include <cutlass/s//#include <cuda_fp8.h>\n#include <cutlass/' deep_gemm/include/deep_gemm/layout/mqa_logits.cuh
MAX_JOBS=8 python setup.py bdist_wheel > $O/dg_build.log 2>&1 || tail -30 $O/dg_build.log; pip -q install dist/*.whl
DGP=$(cd /tmp && python -c "import deep_gemm, os; print(os.path.dirname(deep_gemm.__file__))")
K=deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh
mkdir -p /work/v/prefix /work/v/fixed /work/dgtests
cp $K /work/v/prefix/; git show a6a9339a1140538c151e0e4a5d0660528fb9a1b9:$K > /work/v/fixed/sm90_fp8_gemm_1d1d.cuh
for f in generators.py test_fp8_fp4.py; do git show a6a9339a1140538c151e0e4a5d0660528fb9a1b9:tests/$f > /work/dgtests/$f; done
DR=/work/syncsan/reproduce/deepgemm/dg_race.py
for V in prefix fixed; do
  cp /work/v/$V/sm90_fp8_gemm_1d1d.cuh $DGP/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh
  export DG_JIT_CACHE_DIR=/work/jit_$V
  cd /work/dgtests
  step "$V native"; timeout 900 python $DR /work/dgtests 100 2>&1 | grep -v Warning | tee $O/${V}_native.txt
  step "$V syncsan"
  SYNCSAN_KERNEL=sm90_fp8_gemm_1d1d SYNCSAN_VERBOSE=1 timeout 1500 env LD_PRELOAD=$SAN python $DR /work/dgtests 2 > $O/${V}_syncsan.txt 2>&1
  grep -E "^shape|distinct racing" $O/${V}_syncsan.txt | cut -c1-220
  grep -A2 'syncsan: RACE' $O/${V}_syncsan.txt | sed -E 's/;  *\[void.*$//' | cut -c1-160 | head -9
done
step done
