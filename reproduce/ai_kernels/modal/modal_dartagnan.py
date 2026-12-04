"""Dartagnan (Dat3M 0d5699085, as in validation/) on the litmus tests of repros/ai_kernels/litmus, on a Modal CPU container.
Per test and model (PTX 6.0, 7.5, stock 7.5 with the data-race definition of validation/cat): cat_spec (does any
execution have a data race) and program_spec on the exists clause (PASS = the stale read is reachable).

    MODAL_PROFILE=shreshthrajan modal run syncsan/repros/ai_kernels/modal/modal_dartagnan.py   (from the mfu repo root)
"""
import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).resolve().parent
SYN = HERE.parent.parent.parent
image = (
    modal.Image.from_registry("maven:3-eclipse-temurin-25", add_python="3.12")
    .apt_install("git")
    .run_commands("git clone -q https://github.com/hernanponcedeleon/Dat3M.git /work/Dat3M && cd /work/Dat3M && git checkout -q 0d5699085 "
                  "&& mvn -q clean install -DskipTests > /tmp/build.log 2>&1; tail -5 /tmp/build.log; ls -la /work/Dat3M/dartagnan/target/dartagnan.jar")
    .add_local_dir(SYN / "validation" / "cat", "/work/cat")
    .add_local_dir(HERE.parent / "litmus", "/work/litmus")
)
app = modal.App("syncsan-aik-dartagnan", image=image)

SCRIPT = r"""
cp /work/cat/ptx-v*-race.cat /work/Dat3M/cat/; export DAT3M_HOME=/work/Dat3M; cd /work/Dat3M
printf "test\tmodel\tbound\trace(cat_spec)\tstale(program_spec on exists)\n"
for B in 4 8; do for f in /work/litmus/*.litmus; do t=$(basename $f .litmus); for m in 6.0 7.5 7.5stock; do
  a=$(timeout 600 java -jar dartagnan/target/dartagnan.jar cat/ptx-v$m-race.cat $f --target=ptx --property=cat_spec --bound=$B 2>&1)
  if grep -q "Flag data-race" <<< "$a"; then v=racy; elif grep -q "Result: PASS" <<< "$a"; then v=clean; elif grep -q "Not fully unrolled" <<< "$a"; then v=clean_bounded; else v="error:$(echo "$a" | grep -iE 'error|exception' | head -1 | cut -c1-120)"; fi
  b=$(timeout 600 java -jar dartagnan/target/dartagnan.jar cat/ptx-v$m-race.cat $f --target=ptx --property=program_spec --bound=$B 2>&1)
  if grep -q "Result: PASS" <<< "$b"; then w=allowed; elif grep -q "Result: FAIL" <<< "$b"; then w=forbidden; elif grep -q "Result: UNKNOWN" <<< "$b"; then w=unknown_bounded; else w="error:$(echo "$b" | grep -iE 'error|exception' | head -1 | cut -c1-120)"; fi
  printf "%s\t%s\t%s\t%s\t%s\n" $t $m $B "$v" "$w"
  [ $B = 4 ] && [ $m = 7.5 ] && { echo "----- $t raw (7.5, b4)" >&2; echo "$a" | tail -15 >&2; echo "$b" | tail -8 >&2; }
done; done; done
"""


@app.function(cpu=4, memory=8192, timeout=40 * 60)
def run() -> tuple[str, str]:
    p = subprocess.run(SCRIPT, shell=True, capture_output=True, text=True, executable="/bin/bash")
    return p.stdout, p.stderr


@app.local_entrypoint()
def main():
    out, err = run.remote()
    d = HERE.parent / "litmus" / "dartagnan"
    d.mkdir(exist_ok=True)
    (d / "verdicts.tsv").write_text(out)
    (d / "raw.txt").write_text(err)
    print(out)
