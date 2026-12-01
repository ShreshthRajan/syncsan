"""Compare syncsan with Dartagnan on the suite and write the agreement table.

    python compare.py adv-litmus RUN.tsv        write litmus_adv/: one exists-test per adversarial outcome that differs from native
    python compare.py table RUN.tsv [...]       AGREEMENT.md from dartagnan.tsv, dartagnan_adv.tsv and each syncsan run (a label
                                                per run: RUN.tsv's first column when it has one, else its file name)
    python compare.py check RUN.tsv            exit 1 if a test disagrees and isn't listed in KNOWN_GAPS (CI)

A test's Dartagnan verdict is racy when an execution of the PTX model has a data race (cat/ptx-v*-race.cat), clean when
none does (clean_bounded: none within the loop bound). syncsan's verdict is racy when its run reports a racing pair.
"""
import json, pathlib, re, sys
from collections import defaultdict
ROOT = pathlib.Path(__file__).parent
META = {t["name"]: t for t in json.load(open(ROOT / "tests.json"))}

# Disagreements that follow from what a binary shows, each with why. A test listed here still counts as a disagreement
# in the table; `check` only stops failing on it.
KNOWN_GAPS = {
    "smem_flag_no_acquire": "ld.relaxed.cta.shared and ld.acquire.cta.shared compile to the same LDS: syncsan can't see the missing acquire",
    "reset_after_own_rmw_weakread": "ld.global.cg is weak in PTX but compiles to LDG.E.STRONG.GPU, the same instruction as ld.relaxed.gpu",
    "smem_write_after_flag_release": "0.11 counts a warp's accesses after a flag release, up to its next barrier, as released (the precise version reported false pairs; see CHANGES_0.11.md)",
    "last_block_sc_order": "racy only in executions where the reader's fence.sc comes first in the SC order; syncsan checks the one execution it sees",
}

def dartagnan(path="dartagnan.tsv"):
    d = defaultdict(dict)
    for l in open(ROOT / path):
        t, m, v, s = l.rstrip("\n").split("\t")[:4]
        d[t][m] = v
    return d

def norm(v):
    return "clean" if v in ("clean", "clean_bounded") else v

def runs(path):
    r = defaultdict(dict)
    for l in open(path):
        f = l.rstrip("\n").split("\t")
        if len(f) == 6: f = f[1:]   # a label column in front
        t, mode, n, rc, oc = f
        r[t][mode] = dict(n=int(n), rc=int(rc), oc=oc)
    return r

def outcome(oc):
    return dict(kv.split("=") for kv in oc.split() if "=" in kv)

def adv_litmus(run):
    import gen
    out = ROOT / "litmus_adv"; out.mkdir(exist_ok=True)
    for f in out.glob("*.litmus"): f.unlink()
    n = 0
    for t, m in run.items():
        if "adversarial" not in m or "native" not in m: continue
        a, b = outcome(m["adversarial"]["oc"]), outcome(m["native"]["oc"])
        if a == b or not a: continue
        # only outcomes adversarial mode made: with no race reported it substitutes nothing, and an outcome that differs
        # then is just another interleaving; a poll that timed out on the GPU (SPIN_TIMEOUT) is no execution of the test
        if m.get("syncsan", {}).get("n", 0) <= 0 or "SPIN_TIMEOUT" in m["adversarial"]["oc"] + m["native"]["oc"]: continue
        regs = {k: v for k, v in a.items() if ":" in k}
        cond = " /\\ ".join(f"{k} == {v}" for k, v in regs.items())
        src = gen.to_litmus(next(x for x in gen.T if x["name"] == t)).replace("exists (0 == 0)", f"exists ({cond})")
        (out / f"{t}.litmus").write_text(src); n += 1
    print(f"{n} adversarial outcomes to check")

def table(paths):
    d = dartagnan()
    adv = {}
    if (ROOT / "dartagnan_adv.tsv").exists():
        for l in open(ROOT / "dartagnan_adv.tsv"):
            t, m, v = l.rstrip("\n").split("\t")[:3]
            adv.setdefault(t, {})[m] = v
    R = {pathlib.Path(p).stem: runs(p) for p in paths}
    lines = ["# syncsan against the PTX memory model", "",
             "Each test is one PTX litmus program, generated twice from `suite.py`: as a litmus test for Dartagnan and as a CUDA",
             "kernel for syncsan (`cuda/suite.cu`). Dartagnan checks every execution the PTX 6.0 and 7.5 models allow for a data",
             "race (`cat/ptx-v*-race.cat`: the ISA's definition); syncsan runs the kernel once on a GPU and reports the racing pairs",
             "of that execution. A test agrees when both say racy or both say clean. The models are Dat3M's, with fence.sc",
             "allowed in release and acquire patterns as NVIDIA's own model has it (`cat/`).", ""]
    for label, r in R.items():
        ran = [t for t in META if "syncsan" in r.get(t, {})]
        agree = sum(1 for t in ran if norm(d[t]["7.5"]) == ("racy" if r[t]["syncsan"]["n"] > 0 else "clean"))
        lines.append(f"- **{label}**: {agree}/{len(ran)} agree with Dartagnan (PTX 7.5)")
    v6diff = [t for t in META if norm(d[t]["6.0"]) != norm(d[t]["7.5"])]
    lines.append(f"- PTX 6.0 and 7.5 give the same verdict on {len(META) - len(v6diff)}/{len(META)} tests" + (f" (differ: {', '.join(v6diff)})" if v6diff else ""))
    st = [t for t in META if "7.5stock" in d[t] and norm(d[t]["7.5stock"]) != norm(d[t]["7.5"])]
    lines.append(f"- Dat3M's stock 7.5 model, where fence.sc forms no release or acquire pattern, differs on {len(st)} test(s)" + (f": {', '.join(st)}" if st else ""))
    lines += ["", "| class | test | rule | Dartagnan 6.0 / 7.5 | " + " | ".join(f"syncsan {l}" for l in R) + " | adversarial outcome |",
              "|---|---|---|---|" + "---|" * len(R) + "---|"]
    cls = None
    for t, m in META.items():
        cells = []
        for l, r in R.items():
            x = r.get(t, {})
            if "syncsan" not in x: cells.append("not run"); continue
            n = x["syncsan"]["n"]; v = "racy" if n > 0 else "clean"
            ok = v == norm(d[t]["7.5"])
            cells.append(f"{'' if ok else '**'}{v} ({n}){'' if ok else ' ✗**'}")
        av = adv.get(t, {}).get("7.5")
        last = list(R.values())[-1].get(t, {}) if R else {}
        if av: avs = "allowed" if av == "allowed" else "**forbidden ✗**"
        elif last.get("adversarial") and last.get("native") and outcome(last["adversarial"]["oc"]) == outcome(last["native"]["oc"]): avs = "= native"
        else: avs = ""
        dv = f"{d[t]['6.0']} / {d[t]['7.5']}".replace("clean_bounded", "clean*")
        if "7.5stock" in d[t] and norm(d[t]["7.5stock"]) != norm(d[t]["7.5"]): dv += f" (stock Dat3M: {d[t]['7.5stock']})"
        lines.append(f"| {m['cls'] if m['cls'] != cls else ''} | `{t}` | {m['rule']} | {dv} | " + " | ".join(cells) + f" | {avs} |")
        cls = m["cls"]
    lines += ["", "clean* = no race in any execution within Dartagnan's loop bound (4); the spin loops in those tests are RMWs,",
              "which Dartagnan can't prove terminate. ✗ = disagrees with PTX 7.5.", "", "## Disagreements that follow from the binary", ""]
    lines += [f"- `{t}`: {why}" for t, why in KNOWN_GAPS.items()]
    (ROOT / "AGREEMENT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))

def check(path):
    d = dartagnan(); r = runs(path); bad = []; notrun = []
    for t in META:
        if "syncsan" not in r.get(t, {}): notrun.append(t); continue   # added since the run: no GPU verdict yet
        v = "racy" if r[t]["syncsan"]["n"] > 0 else "clean"
        if v != norm(d[t]["7.5"]) and t not in KNOWN_GAPS: bad.append(f"{t}: syncsan {v}, PTX 7.5 {d[t]['7.5']}")
    for t, m in META.items():   # the oracle itself must match what the test was written to show
        for mv in ("6.0", "7.5"):
            if norm(d[t][mv]) != m["expect"]: bad.append(f"{t}: Dartagnan {mv} says {d[t][mv]}, the test expects {m['expect']}")
    if notrun: print(f"{len(notrun)} tests not in {path} (no GPU verdict yet): {', '.join(notrun)}")
    print("\n".join(bad) or f"all {len(META) - len(notrun)} tests run agree (or are known gaps)")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    cmd = sys.argv[1]
    if cmd == "adv-litmus": adv_litmus(runs(sys.argv[2]))
    elif cmd == "table": table(sys.argv[2:])
    elif cmd == "check": check(sys.argv[2])
