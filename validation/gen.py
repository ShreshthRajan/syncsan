"""Generate the suite two ways: PTX litmus tests for Dartagnan (litmus/) and one CUDA program for syncsan (cuda/suite.cu).

    python gen.py            write litmus/*.litmus, cuda/suite.cu and tests.json
"""
import json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from suite import T

ROOT = pathlib.Path(__file__).parent
REG = re.compile(r"\br(\d+)\b")

def litmus_op(op):
    """Our op -> Dartagnan's litmus syntax."""
    op = op.replace("ld.volatile ", "ld.relaxed.sys ").replace("st.volatile ", "st.relaxed.sys ")
    m = re.match(r"atom\.(\w+)\.(\w+)\.(add64|max64) (r\d+), (\w+), (\w+)$", op)
    if m:
        sem, sc, kind, r, loc, v = m.groups()
        return f"atom.{sem}.{sc}.add {r}, {loc}, {v if kind == 'add64' else 0}"
    return op

def locations(t):
    locs = []
    for _, ops in t["threads"]:
        for op in ops:
            if op.endswith(":") or op.split()[0] in ("beq", "bne", "goto", "add", "delay") or op.startswith("fence") or op.startswith("bar"):
                continue
            for tok in re.split(r"[ ,]+", op)[1:]:
                if re.fullmatch(r"[a-z]\w*", tok) and not re.fullmatch(r"r\d+", tok) and tok not in locs:
                    locs.append(tok)
    return locs

def regs_of(ops):
    rs = []
    for op in ops:
        for m in REG.finditer(op if not op.endswith(":") else ""):
            if m.group(0) not in rs: rs.append(m.group(0))
    return rs

def to_litmus(t):
    locs = locations(t)
    th = t["threads"]
    lines = [f"PTX {t['name']}", '"' + t["rule"] + '"', "{"]
    lines += [f"{l}=0;" for l in locs]
    for i, (_, ops) in enumerate(th):
        lines += [f"P{i}:{r}=0;" for r in regs_of(ops)]
    lines.append("}")
    cols = [[litmus_op(o) for o in ops if not o.startswith("delay ")] for _, ops in th]
    heads = [f"P{i}@cta {c},gpu 0" for i, (c, _) in enumerate(th)]
    w = [max([len(h)] + [len(o) for o in col]) for h, col in zip(heads, cols)]
    lines.append(" " + " | ".join(h.ljust(w[i]) for i, h in enumerate(heads)) + " ;")
    for k in range(max(len(c) for c in cols)):
        lines.append(" " + " | ".join((cols[i][k] if k < len(cols[i]) else "").ljust(w[i]) for i in range(len(cols))) + " ;")
    lines.append("exists (0 == 0)")   # the race check (cat_spec) needs no outcome; adversarial checks write their own
    return "\n".join(lines) + "\n"

# ---------------------------------------------------------------- CUDA
SPIN_MAX = 1 << 22
def cuda_thread(t, i, ops, space, slots):
    """Body for litmus thread i: lane 0 does the memory operations, every lane follows the control flow."""
    out, labels_in_loop = [], set()
    labels = [o[:-1] for o in ops if o.endswith(":")]
    def addr(loc):
        if space.get(loc) == "shared":
            return f"sa(&S[{slots[loc] * 32}])", "shared", "r"
        return f"(G + {slots[loc] * 32})", "global", "l"
    def val(v):
        return v if re.fullmatch(r"r\d+", v) else f"{int(v)}u"
    loop = set()   # indices of ops inside a spin loop (between a label and the last branch back to it)
    for a, op in enumerate(ops):
        if op.endswith(":"):
            back = [b for b, o in enumerate(ops) if b > a and o.split()[0] in ("beq", "bne", "goto") and o.split()[-1] == op[:-1]]
            if back: loop.update(range(a + 1, back[-1] + 1))
    for idx, op in enumerate(ops):
        in_loop = idx in loop
        if op.endswith(":"):
            lab = op[:-1]
            out.append(f"P{i}_{lab}:; if (++spins > {SPIN_MAX}u) {{ timeout = 1; goto P{i}_end; }}")
            continue
        p = re.split(r"[ ,]+", op.strip())
        o = p[0]
        if o in ("beq", "bne"):
            out.append(f"if ({p[1]} {'==' if o == 'beq' else '!='} {val(p[2])}) goto P{i}_{p[3]};")
            continue
        if o == "goto":
            out.append(f"goto P{i}_{p[1]};"); continue
        if o == "delay":   # CUDA only (see suite.py): every lane waits, so the warp stays converged
            out.append(f'{{ unsigned long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); do {{ asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); }} while (t1 - t0 < {int(p[1])}ull * 1000ull); }}')
            continue
        if o == "add":
            out.append(f"{p[1]} = {val(p[2])} + {val(p[3])};"); continue
        if o.startswith("bar.cta.sync"):
            out.append(f'asm volatile("bar.sync {int(p[1])};" ::: "memory");'); continue
        if o.startswith("fence."):
            out.append(f'if (lane == 0) asm volatile("{o};" ::: "memory");'); continue
        q = o.split(".")
        if q[0] in ("ld", "st"):
            loc = p[2] if q[0] == "ld" else p[1]
            a, sp, cons = addr(loc)
            sem = q[1]
            if sem == "weak":
                qual = "cg." if (q[0] == "ld" and in_loop and sp == "global") else ""
                ptx = f"{q[0]}.{sp}.{qual}u32"
            elif sem == "volatile":
                ptx = f"{q[0]}.volatile.{sp}.u32"
            else:
                ptx = f"{q[0]}.{sem}.{q[2]}.{sp}.u32"
            if q[0] == "ld":
                out.append(f'if (lane == 0) asm volatile("{ptx} %0, [%1];" : "=r"({p[1]}) : "{cons}"({a}) : "memory"); {p[1]} = __shfl_sync(~0u, {p[1]}, 0);')
            else:
                out.append(f'if (lane == 0) asm volatile("{ptx} [%0], %1;" :: "{cons}"({a}), "r"({val(p[2])}) : "memory");')
            continue
        if q[0] == "red":
            a, sp, cons = addr(p[1])
            out.append(f'if (lane == 0) asm volatile("red.{q[1]}.{q[2]}.{sp}.add.u32 [%0], %1;" :: "{cons}"({a}), "r"({val(p[2])}) : "memory");')
            continue
        if q[0] == "atom":
            sem, sc, kind = q[1], q[2], q[3]
            r, loc = p[1], p[2]
            if kind in ("add64", "max64"):
                # the CUDA intrinsic, so the compiler lowers it as it would in user code (a CAS loop on shared memory)
                assert space.get(loc) == "shared", "64-bit atomics are for the shared-memory lowering tests"
                fn = "atomicAdd" if kind == "add64" else "atomicMax"
                out.append(f"if (lane == 0) {r} = (unsigned){fn}(&S64[{slots[loc] * 16}], (unsigned long long){val(p[3])}); {r} = __shfl_sync(~0u, {r}, 0);")
                continue
            a, sp, cons = addr(loc)
            if kind == "cas":
                ptx = f"atom.{sem}.{sc}.{sp}.cas.b32 %0, [%1], %2, %3;"
                args = f'"r"({val(p[3])}), "r"({val(p[4])})'
            else:
                k2 = {"add": "add.u32", "exch": "exch.b32"}[kind]
                ptx = f"atom.{sem}.{sc}.{sp}.{k2} %0, [%1], %2;"
                args = f'"r"({val(p[3])})'
            out.append(f'if (lane == 0) asm volatile("{ptx}" : "=r"({r}) : "{cons}"({a}), {args} : "memory"); {r} = __shfl_sync(~0u, {r}, 0);')
            continue
        raise SystemExit(f"{t['name']}: can't translate {op!r}")
    return out

def to_cuda(tests):
    src = ['// Generated by gen.py from suite.py: one kernel per litmus test. Litmus thread i is warp w of block c;',
           '// lane 0 performs the memory operations and every lane follows the control flow.',
           '#include <cstdio>', '#include <cstring>', '#include <cstdlib>',
           '#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)',
           '__device__ __forceinline__ unsigned sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }', '']
    table = []
    for t in tests:
        th, space = t["threads"], t["space"]
        locs = locations(t)
        slots = {l: k for k, l in enumerate(locs)}
        ctas = sorted({c for c, _ in th})
        warps = {}
        for i, (c, _) in enumerate(th):
            warps.setdefault(c, []).append(i)
        nwarps = max(len(v) for v in warps.values())
        allregs = sorted({r for _, ops in th for r in regs_of(ops)}, key=lambda r: int(r[1:]))
        k = [f"__global__ void k_{t['name']}(unsigned* G, unsigned* R) {{",
             "  const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31; (void)lane;",
             f"  __shared__ unsigned S[{32 * max(1, len(locs))}]; __shared__ unsigned long long S64[{16 * max(1, len(locs))}];",
             f"  if (threadIdx.x < {len(locs)}) {{ S[threadIdx.x * 32] = 0; S64[threadIdx.x * 16] = 0; }}",
             "  __syncthreads();",
             "  unsigned " + ", ".join(f"{r} = 0" for r in allregs or ["r0"]) + ", spins = 0, timeout = 0; (void)spins;"]
        for c in ctas:
            for wi, i in enumerate(warps[c]):
                k.append(f"  if (blockIdx.x == {c} && w == {wi}) {{  // P{i}")
                k += ["    " + s for s in cuda_thread(t, i, th[i][1], space, slots)]
                k.append(f"    P{i}_end:;")
                k.append(f"    if (lane == 0) {{ " + " ".join(f"R[{i} * 16 + {int(r[1:])}] = {r};" for r in allregs) + f" R[{i} * 16 + 15] = timeout; }}")
                k.append("  }")
        k.append("  __syncthreads();   // the final shared values are read after every warp of the block is done")
        sh = [l for l in locs if space.get(l) == "shared"]
        if sh:
            k.append("  if (blockIdx.x == 0 && threadIdx.x == 0) { " + " ".join(
                f"R[1000 + {slots[l]}] = S[{slots[l] * 32}] + (unsigned)S64[{slots[l] * 16}];" for l in sh) + " }")
        k.append("}")
        src += k + [""]
        table.append((t["name"], len(ctas), nwarps, len(th), locs, [regs_of(ops) for _, ops in th]))
    src.append("int main(int argc, char** argv) {")
    src.append('  if (argc < 2) { printf("usage: suite TEST\\n"); return 2; }')
    src.append("  unsigned *G, *R; CK(cudaMalloc(&G, 1 << 16)); CK(cudaMalloc(&R, 1 << 16));")
    src.append("  CK(cudaMemset(G, 0, 1 << 16)); CK(cudaMemset(R, 0, 1 << 16));")
    src.append("  int nth = 0; const char** locn = nullptr; int nloc = 0; const int (*rg)[2] = nullptr; int nrg = 0;")
    for name, nb, nw, nth, locs, regs in table:
        ln = "{" + ", ".join(f'"{l}"' for l in locs) + "}"
        src.append(f'  static const char* L_{name}[] = {ln if locs else "{nullptr}"};')
        rl = [f"{{{ti}, {int(r[1:])}}}" for ti, rs in enumerate(regs) for r in rs]
        src.append(f'  static const int RG_{name}[][2] = {{{", ".join(rl) if rl else "{-1, -1}"}}};')
    src.append("  const char* c = argv[1];")
    first = True
    for name, nb, nw, nth, locs, regs in table:
        src.append(f'  {"if" if first else "else if"} (!strcmp(c, "{name}")) {{ k_{name}<<<{nb}, {32 * nw}>>>(G, R); nth = {nth}; locn = L_{name}; nloc = {len(locs)}; rg = RG_{name}; nrg = {sum(len(r) for r in regs)}; }}')
        first = False
    src.append('  else { printf("unknown test %s\\n", c); return 2; }')
    src.append("  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());")
    src.append("  unsigned h[1 << 14], g[1 << 14]; CK(cudaMemcpy(h, R, sizeof h, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g, G, sizeof g, cudaMemcpyDeviceToHost));")
    src.append('  printf("OUTCOME %s", c); int to = 0;')
    src.append('  for (int i = 0; i < nth; ++i) to |= h[i * 16 + 15];')
    src.append('  for (int k = 0; k < nrg; ++k) printf(" P%d:r%d=%u", rg[k][0], rg[k][1], h[rg[k][0] * 16 + rg[k][1]]);')
    src.append('  for (int l = 0; l < nloc; ++l) printf(" %s=%u", locn[l], h[1000 + l] + g[l * 32]);   // a location is shared or global: the other is 0')
    src.append('  printf("%s\\n", to ? " SPIN_TIMEOUT" : ""); return 0;')
    src.append("}")
    return "\n".join(src) + "\n"

def main():
    (ROOT / "litmus").mkdir(exist_ok=True); (ROOT / "cuda").mkdir(exist_ok=True)
    names = set()
    for t in T:
        assert t["name"] not in names, t["name"]; names.add(t["name"])
        (ROOT / "litmus" / f"{t['name']}.litmus").write_text(to_litmus(t))
    (ROOT / "cuda" / "suite.cu").write_text(to_cuda(T))
    meta = [{k: t[k] for k in ("name", "cls", "rule", "expect", "note")} | {"regs": {f"P{i}": regs_of(ops) for i, (_, ops) in enumerate(t["threads"])}, "locs": locations(t)} for t in T]
    (ROOT / "tests.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(T)} tests")

if __name__ == "__main__":
    main()
