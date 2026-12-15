#!/usr/bin/env bash
# Run only inside a disposable, offline GPU sandbox. This executes third-party code.
set -euo pipefail
if [[ $# != 3 || $1 != --run-untrusted || ! $3 =~ ^(first|second)$ ]]; then
    echo 'Usage: bash gpu.sh --run-untrusted KERNELBENCH_CHECKOUT first|second' >&2
    exit 2
fi
unset LD_PRELOAD SYNCSAN_ADVERSARIAL CUDA_MODULE_LOADING
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4
root=$(mktemp -d)
echo "Local logs and prepared files: $root"
python3 -I "$(dirname "$0")/verify.py" --prepare "$2" "$root/arms"
so=$(syncsan where)
[[ -s $so ]]

run() {
    local arm=$1 mode=$2 script=check.py limit=100 rc=0
    local log="$root/$arm-$mode.log"
    local -a opts=(TORCH_EXTENSIONS_DIR="$root/ext-$arm")
    case $mode in
        benchmark) script=benchmark.py; limit=150 ;;
        detector|control|adversarial)
            opts+=(LD_PRELOAD="$so" SYNCSAN_KERNEL=kimi_decode_megakernel SYNCSAN_VERBOSE=1 SYNCSAN_SHADOW_BITS=27)
            if [[ $mode == control ]]; then opts+=(SYNCSAN_ADVERSARIAL=control); fi
            if [[ $mode == adversarial ]]; then opts+=(SYNCSAN_ADVERSARIAL=1); fi ;;
    esac
    # Preload only Python. The grader resolves its inputs relative to the working directory.
    timeout -k 5 "$limit" env "${opts[@]}" python3 -I -c '
import os, runpy, sys
folder, script = sys.argv[1:]
os.chdir(folder)
sys.path.insert(0, folder)
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
' "$root/arms/$arm" "$script" >"$log" 2>&1 || rc=$?
    echo "$arm $mode exit=$rc"
    grep -E '^(PASS$|FAIL:|peak_fraction:|RESULT:|syncsan: ([0-9]+ instrumented launches|ADVERSARIAL .* loads ))' "$log" || true
    if [[ $mode =~ ^(detector|control|adversarial)$ ]]; then
        grep -q '^syncsan: instrumenting kimi_decode_megakernel' "$log"
        grep -Eq '^syncsan: [1-9][0-9]* instrumented launches,' "$log"
        if [[ $rc == 0 ]]; then grep -q '^syncsan: 12 instrumented launches,' "$log"; fi
        if [[ $mode == control ]]; then grep -q '^syncsan: ADVERSARIAL (control)' "$log"; fi
        if [[ $mode == adversarial ]]; then grep -q '^syncsan: ADVERSARIAL .* loads returned' "$log"; fi
    fi
    # Continue after a numerical failure so the other arm and repeats still run.
    if [[ $script == benchmark.py ]]; then
        [[ $rc == 0 ]] && grep -qx 'RESULT: OK' "$log"
    elif [[ $rc == 1 ]]; then
        grep -Eq '^FAIL: (attention case )?seed [0-9]+ ctx [0-9]+: (bad output shape/finite|[[:alnum:]_]+ cosine )' "$log"
    else
        [[ $rc == 0 ]] && grep -qx PASS "$log"
    fi
}

if [[ $3 == first ]]; then
    for a in original repair delay repair_delay; do run "$a" native; done
    for a in repair_delay delay repair original; do run "$a" repeat; done
else
    for i in 1 2 3 4; do
        order=(repair original)
        if (( i % 2 == 0 )); then order=(original repair); fi
        for a in "${order[@]}"; do run "$a" "native$i"; done
    done
    for m in detector control adversarial; do
        for a in original repair; do run "$a" "$m"; done
    done
fi
for a in original repair; do run "$a" benchmark; done
