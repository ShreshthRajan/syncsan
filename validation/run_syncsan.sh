#!/bin/bash
# Run every test in four modes. TSV columns: test, mode, racing_pairs, exit, outcome.
# Usage: run_syncsan.sh SYNCSAN_SO OUT.tsv [arch]
set -uo pipefail
cd "$(dirname "$0")" || exit 1
SO=$1; OUT=$2; ARCH=${3:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
work=$(mktemp -d) || exit 1
trap 'rm -f "$work/vsuite"; rmdir "$work"' EXIT
nvcc -O2 -lineinfo -arch="sm_$ARCH" -o "$work/vsuite" cuda/suite.cu || exit 1
tests=$(python3 -c 'import json; print(" ".join(x["name"] for x in json.load(open("tests.json"))))') || exit 1
[[ -n "$tests" ]] || exit 1
: > "$OUT" || exit 1
: > "$OUT.reports" || exit 1
fail=0
unset LD_PRELOAD SYNCSAN_ADVERSARIAL
for t in $tests; do
  for mode in native syncsan adversarial control; do
    case $mode in
      native) env=(SYNCSAN_NONE=1) ;;
      syncsan) env=(LD_PRELOAD=$SO) ;;
      adversarial) env=(LD_PRELOAD=$SO SYNCSAN_ADVERSARIAL=1) ;;
      control) env=(LD_PRELOAD=$SO SYNCSAN_ADVERSARIAL=control) ;;
    esac
    # Keep timeout outside the preload; otherwise NVBit consumes it before the child starts.
    out=$(timeout 120 env "${env[@]}" "$work/vsuite" "$t" 2>&1); rc=$?
    n=$(grep -c 'syncsan: RACE' <<< "$out")
    if [[ $mode != native ]] && ! grep -Eq '^syncsan: [1-9][0-9]* instrumented launches,' <<< "$out"; then n=-1; fi
    oc=$(grep "^OUTCOME $t " <<< "$out" | cut -d' ' -f3-)
    if [[ $oc == *$'\n'* ]]; then oc=''; fi
    if (( rc != 0 || n < 0 )) || [[ -z $oc || ( $mode == syncsan && $oc == *SPIN_TIMEOUT* ) ]]; then fail=1; fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$t" "$mode" "$n" "$rc" "$oc" >> "$OUT" || exit 1
    if [[ $mode == syncsan && $n -gt 0 ]]; then
      grep -A3 'syncsan: RACE' <<< "$out" | head -8 | sed "s/^/  [$t] /" >> "$OUT.reports"
    fi
  done
done
echo "$(wc -l < "$OUT") runs in $OUT"
exit "$fail"
