#!/bin/bash
# Run every litmus test through Dartagnan on the PTX 6.0 and 7.5 models with the ISA's data-race definition added
# (cat/ptx-v*-race.cat: fence.sc fixed to form release/acquire patterns, as NVIDIA's model has it; 7.5stock: Dat3M's
# 7.5 model unchanged), and write dartagnan.tsv: test, model, verdict (racy / clean / clean_bounded / error), seconds.
# Needs Dartagnan built ($DAT3M) and Java 25 on the PATH, or DOCKER=1 (or no java) to run it in maven:3-eclipse-temurin-25.
set -uo pipefail
cd "$(dirname "$0")"
DAT3M=${DAT3M:-/tmp/be65/dat/Dat3M}
BOUND=${BOUND:-4}
cp cat/ptx-v*-race.cat "$DAT3M/cat/"
# ADV=1: instead, for each adversarial outcome in litmus_adv/ (compare.py adv-litmus), whether the model allows it
# (program_spec on its exists clause: PASS = some execution reaches it) -> dartagnan_adv.tsv
run() { # inside the container or locally: all tests, one JVM start each
  if [ -n "${ADV:-}" ]; then
    for f in litmus_adv/*.litmus; do
      [ -e "$f" ] || continue
      t=$(basename "$f" .litmus)
      for m in 6.0 7.5; do
        out=$(cd "$D" && java -jar "$D/dartagnan/target/dartagnan.jar" "$D/cat/ptx-v$m-race.cat" "$OLDPWD/$f" --target=ptx --property=program_spec --bound=$BOUND 2>&1)
        if grep -q "Result: PASS" <<< "$out"; then v=allowed; elif grep -q "Result: FAIL" <<< "$out"; then v=forbidden; else v=error; fi
        printf "%s\t%s\t%s\n" "$t" "$m" "$v"
      done
    done
    return
  fi
  for f in litmus/*.litmus; do
    t=$(basename "$f" .litmus)
    for m in 6.0 7.5 7.5stock; do
      s=$(date +%s.%N)
      out=$(cd "$D" && java -jar "$D/dartagnan/target/dartagnan.jar" "$D/cat/ptx-v$m-race.cat" "$OLDPWD/$f" --target=ptx --property=cat_spec --bound=$BOUND 2>&1)
      e=$(date +%s.%N)
      if grep -q "Flag data-race" <<< "$out"; then v=racy; elif grep -q "Result: PASS" <<< "$out"; then v=clean; elif grep -q "Not fully unrolled loops" <<< "$out"; then v=clean_bounded; else v=error; fi
      printf "%s\t%s\t%s\t%.1f\n" "$t" "$m" "$v" "$(echo "$e - $s" | bc)"
      [ "$v" = error ] && echo "$out" | grep -v WARN | tail -5 >&2
    done
  done
}
OUTF=dartagnan.tsv; [ -n "${ADV:-}" ] && OUTF=dartagnan_adv.tsv
if [ "${DOCKER:-}" = 1 ] || ! command -v java >/dev/null; then
  docker run --rm -v "$DAT3M":/dat3m -v "$PWD":/v -w /v -e D=/dat3m -e DAT3M_HOME=/dat3m -e BOUND=$BOUND -e ADV="${ADV:-}" maven:3-eclipse-temurin-25 bash -c "$(declare -f run); apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y bc >/dev/null 2>&1; run" > $OUTF
else
  D=$DAT3M run > $OUTF
fi
echo "$(wc -l < $OUTF) verdicts in $OUTF"
