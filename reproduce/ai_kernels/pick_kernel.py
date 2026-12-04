"""Pick the kernel syncsan should check in each solution: the __global__ (or launched @triton.jit) whose body holds
the cross-block sync. Prints  file<TAB>kernel<TAB>all kernels."""
import re, sys, glob, os
GL = re.compile(r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(?:static\s+)?(?:void)\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(\w+)\s*\(")
SYNC = re.compile(r"grid\.sync|this_grid|atomic|volatile|acquire|ld\.acquire|red\.release|__threadfence\(\)|grid_barrier|gbar|barrier")
def kernels(t):
    out = []
    ms = list(GL.finditer(t))
    for i, m in enumerate(ms):
        body = t[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(t)]
        out.append((m.group(1), len(body), len(SYNC.findall(body[:200000]))))
    for m in re.finditer(r"@triton\.jit[^\n]*\n\s*def\s+(\w+)", t):
        if re.search(r"\b%s\s*\[" % m.group(1), t):   # launched with a grid
            out.append((m.group(1), 0, 1))
    return out
for f in sys.argv[1:]:
    ks = kernels(open(f).read())
    best = max(ks, key=lambda k: (k[2] > 0, k[1])) if ks else ("?", 0, 0)
    print(f"{os.path.basename(f)}\t{best[0]}\t{','.join(k[0] for k in ks)}")
