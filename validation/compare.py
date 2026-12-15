"""Compare syncsan with Dartagnan on the suite and write the agreement table.

    python compare.py adv-litmus RUN.tsv        write litmus_adv/: one exists-test per adversarial outcome that differs from native
    python compare.py table RUN.tsv [...]       AGREEMENT.md from dartagnan.tsv, dartagnan_adv.tsv and each syncsan run (a label
                                                per run: RUN.tsv's first column when it has one, else its file name)
    python compare.py check RUN.tsv            require a complete run and reject unexpected disagreements (CI)

A test's Dartagnan verdict is racy when an execution of the PTX model has a data race (cat/ptx-v*-race.cat), clean when
none does (clean_bounded: none within the loop bound). syncsan's verdict is racy when its run reports a racing pair.
"""
import json, pathlib, re, sys
from collections import defaultdict
ROOT = pathlib.Path(__file__).parent
META = {t["name"]: t for t in json.loads((ROOT / "tests.json").read_text())}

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
    for l in (ROOT / path).read_text().splitlines():
        t, m, v, s = l.rstrip("\n").split("\t")[:4]
        d[t][m] = v
    return d

def norm(v):
    return "clean" if v in ("clean", "clean_bounded") else v

MODES = ("native", "syncsan", "adversarial", "control")

def invalid(t, row):
    if row is None: return "not run"
    if row["rc"]: return f"exit {row['rc']}"
    if row["n"] < 0: return "no instrumentation"
    fields = row["oc"].split()
    if not fields: return "missing outcome"
    timeout = fields[-1] == "SPIN_TIMEOUT"
    if timeout: fields.pop()
    expected = set(META[t]["locs"])
    expected.update(f"{p}:{r}" for p, regs in META[t]["regs"].items() for r in regs)
    if (len(fields) != len(expected) or any(not re.fullmatch(r"[^=]+=[0-9]+", f) for f in fields)
            or {f.split("=")[0] for f in fields} != expected):
        return "incomplete outcome"
    return "spin timeout" if timeout else None

def verdict(t, modes):
    row = modes.get("syncsan")
    return invalid(t, row) or ("racy" if row["n"] else "clean")

def runs(path):
    r = defaultdict(dict)
    for l in pathlib.Path(path).read_text().splitlines():
        f = l.rstrip("\n").split("\t")
        if len(f) == 6: f = f[1:]   # a label column in front
        t, mode, n, rc, oc = f
        if t not in META or mode not in MODES or mode in r[t]:
            raise ValueError(f"{path}: unexpected or duplicate row: {t} {mode}")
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
        if any(invalid(t, m.get(mode)) for mode in MODES): continue
        a, b = outcome(m["adversarial"]["oc"]), outcome(m["native"]["oc"])
        if a == b or not a: continue
        # only outcomes adversarial mode made: with no race reported it substitutes nothing, and an outcome that differs
        # then is just another interleaving; a poll that timed out on the GPU (SPIN_TIMEOUT) is no execution of the test
        if verdict(t, m) != "racy": continue
        regs = {k: v for k, v in a.items() if ":" in k}
        if not regs: continue
        cond = " /\\ ".join(f"{k} == {v}" for k, v in regs.items())
        src = gen.to_litmus(next(x for x in gen.T if x["name"] == t)).replace("exists (0 == 0)", f"exists ({cond})")
        (out / f"{t}.litmus").write_text(src); n += 1
    print(f"{n} adversarial outcomes to check")

def table(paths):
    d = dartagnan()
    adv = {}
    if (ROOT / "dartagnan_adv.tsv").exists():
        for l in (ROOT / "dartagnan_adv.tsv").read_text().splitlines():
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
        values = {t: verdict(t, r.get(t, {})) for t in META}
        ran = [t for t, v in values.items() if v in ("racy", "clean")]
        agree = sum(norm(d[t]["7.5"]) == values[t] for t in ran)
        missing = sum(v == "not run" for v in values.values())
        lines.append(f"- **{label}**: {agree}/{len(ran)} valid verdicts agree with Dartagnan (PTX 7.5); "
                     f"{len(META) - len(ran) - missing} invalid, {missing} missing")
    v6diff = [t for t in META if norm(d[t]["6.0"]) != norm(d[t]["7.5"])]
    lines.append(f"- PTX 6.0 and 7.5 give the same verdict on {len(META) - len(v6diff)}/{len(META)} tests" + (f" (differ: {', '.join(v6diff)})" if v6diff else ""))
    st = [t for t in META if "7.5stock" in d[t] and norm(d[t]["7.5stock"]) != norm(d[t]["7.5"])]
    lines.append(f"- Dat3M's stock 7.5 model, where fence.sc forms no release or acquire pattern, differs on {len(st)} test(s)" + (f": {', '.join(st)}" if st else ""))
    lines += ["", "| class | test | rule | Dartagnan 6.0 / 7.5 | " + " | ".join(f"syncsan {l}" for l in R) + " | archived register query (PTX 7.5) |",
              "|---|---|---|---|" + "---|" * len(R) + "---|"]
    cls = None
    for t, m in META.items():
        cells = []
        for l, r in R.items():
            x = r.get(t, {})
            v = verdict(t, x)
            if v not in ("clean", "racy"): cells.append(v); continue
            n = x["syncsan"]["n"]
            ok = v == norm(d[t]["7.5"])
            cells.append(f"{'' if ok else '**'}{v} ({n}){'' if ok else ' ✗**'}")
        av = adv.get(t, {}).get("7.5")
        avs = "**forbidden ✗**" if av == "forbidden" else (av or "")
        dv = f"{d[t]['6.0']} / {d[t]['7.5']}".replace("clean_bounded", "clean*")
        if "7.5stock" in d[t] and norm(d[t]["7.5stock"]) != norm(d[t]["7.5"]): dv += f" (stock Dat3M: {d[t]['7.5stock']})"
        lines.append(f"| {m['cls'] if m['cls'] != cls else ''} | `{t}` | {m['rule']} | {dv} | " + " | ".join(cells) + f" | {avs} |")
        cls = m["cls"]
    lines += ["", "clean* = no race in any execution within Dartagnan's loop bound (4); the spin loops in those tests are RMWs,",
              "which Dartagnan can't prove terminate. ✗ = disagrees with PTX 7.5.", "", "The last column is from `dartagnan_adv.tsv` (archived T4 0.11 register queries only). It does not score H100 outcomes.", "", "## Known disagreements", ""]
    lines += [f"- `{t}`: {why}" for t, why in KNOWN_GAPS.items()]
    (ROOT / "AGREEMENT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))

def check(path):
    d = dartagnan(); r = runs(path); bad = []; timeouts = []
    for t in META:
        modes = r.get(t, {})
        for mode in MODES:
            reason = invalid(t, modes.get(mode))
            # The bounded poll can expire even natively. This invalidates the
            # register comparison, not a separate successful detector run.
            if reason == "spin timeout" and mode != "syncsan":
                timeouts.append(f"{t}/{mode}")
            elif reason:
                bad.append(f"{t}/{mode}: {reason}")
        v = verdict(t, modes)
        if v in ("clean", "racy") and v != norm(d[t]["7.5"]) and t not in KNOWN_GAPS:
            bad.append(f"{t}: syncsan {v}, PTX 7.5 {d[t]['7.5']}")
    for t, m in META.items():   # the oracle itself must match what the test was written to show
        for mv in ("6.0", "7.5"):
            if norm(d[t][mv]) != m["expect"]: bad.append(f"{t}: Dartagnan {mv} says {d[t][mv]}, the test expects {m['expect']}")
    if timeouts: print("Excluded from outcome comparison (spin timeout): " + ", ".join(timeouts))
    print("\n".join(bad) or f"all {len(META)} detector verdicts agree (or are known gaps)")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    cmd = sys.argv[1]
    if cmd == "adv-litmus": adv_litmus(runs(sys.argv[2]))
    elif cmd == "table": table(sys.argv[2:])
    elif cmd == "check": check(sys.argv[2])
