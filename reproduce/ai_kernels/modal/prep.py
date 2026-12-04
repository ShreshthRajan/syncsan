"""Lay out one run directory per case of cases.tsv (as daytona/ai_kernels.sh does), splitting concatenated sidecars.

Two Mega solutions were published as one file with their sidecar appended after a marker
("# ===== sidecar: NAME (... bytes, loaded by solution.py) ====="): solution.py is the part before it, NAME the part after.

    python prep.py AIK_DIR RUNS_DIR
"""
import re
import shutil
import sys
from pathlib import Path

A, R = Path(sys.argv[1]), Path(sys.argv[2])
MARK = re.compile(r"^# =+\n# ===== sidecar: (\S+) \(.*\) =====\n# =+\n", re.M)

for n, line in enumerate((A / "cases.tsv").read_text().splitlines(), 1):
    bench, file, ker, pdir, graded, sync = line.split("\t")
    w = R / str(n)
    shutil.rmtree(w, ignore_errors=True)
    if bench == "hard":   # check.py imports src/ from two levels up
        (w / "problems").mkdir(parents=True)
        shutil.copytree(A / "kbhard" / "src", w / "src")
        shutil.copytree(A / pdir, w / "problems" / "p")
        w = w / "problems" / "p"
    else:
        shutil.copytree(A / pdir, w)
    src = (A / f"kb{bench}" / "solutions" / file).read_text()
    parts = MARK.split(src)
    (w / "solution.py").write_text(parts[0].rstrip() + "\n")
    for name, body in zip(parts[1::2], parts[2::2]):
        (w / name).write_text(body.lstrip("\n"))
    (w / "CASE").write_text(f"{n}\t{line}\n")
    print(n, w, "sidecars:", parts[1::2] or "-")
