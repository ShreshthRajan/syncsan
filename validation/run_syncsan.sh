#!/bin/bash
# Run every test of the suite natively and under syncsan (report, adversarial, control) and write a TSV row per run:
#   test  mode  racing_pairs  exit  outcome
# Usage: run_syncsan.sh SYNCSAN_SO OUT.tsv [arch]   (builds cuda/suite.cu for the GPU it runs on)
set -uo pipefail
cd "$(dirname "$0")"
SO=$1; OUT=$2; ARCH=${3:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
nvcc -O2 -lineinfo -arch=sm_$ARCH -o /tmp/vsuite cuda/suite.cu 2>&1 | grep -v -i warning | grep -v '^\s*$' | grep -v -E '^\s+\^|declared but never|was set but never|label .* was declared' | head -5
: > "$OUT"
for t in $(python3 -c 'import json; print(" ".join(x["name"] for x in json.load(open("tests.json"))))'); do
  for mode in native syncsan adversarial control; do
    case $mode in
      native) env=(SYNCSAN_NONE=1) ;;
      syncsan) env=(LD_PRELOAD=$SO) ;;
      adversarial) env=(LD_PRELOAD=$SO SYNCSAN_ADVERSARIAL=1) ;;
      control) env=(LD_PRELOAD=$SO SYNCSAN_ADVERSARIAL=control) ;;
    esac
    # timeout outside the preload: syncsan preloaded into timeout itself never sees the kernel and prints nothing
    out=$(timeout 120 env "${env[@]}" /tmp/vsuite "$t" 2>&1); rc=$?
    n=$(grep -c "syncsan: RACE" <<< "$out")
    if [ "$mode" != native ] && ! grep -q "syncsan: [0-9]* instrumented launch" <<< "$out"; then n=-1; fi   # syncsan didn't run: not a verdict
    oc=$(grep -m1 '^OUTCOME' <<< "$out" | cut -d' ' -f3-)
    printf "%s\t%s\t%s\t%s\t%s\n" "$t" "$mode" "$n" "$rc" "$oc" >> "$OUT"
    [ "$mode" = syncsan ] && [ "$n" -gt 0 ] && grep -A3 "syncsan: RACE" <<< "$out" | head -8 | sed "s/^/  [$t] /" >> "$OUT.reports"
  done
done
echo "$(wc -l < "$OUT") runs in $OUT"
