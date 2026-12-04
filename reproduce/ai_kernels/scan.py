"""Flag source files that may synchronize between thread blocks through global memory.

    python scan.py TEXTFILE_OR_DIR...   (or import flags())

A flag is a lexical hint only; every flagged kernel is then read by hand (see SURVEY.md).
"""
import re, sys, pathlib

PAT = {
    "grid_sync":   r"\bgrid\.sync\s*\(|this_grid\s*\(|cudaLaunchCooperativeKernel|grid_group|cg::sync\s*\(\s*grid",
    "threadfence": r"__threadfence\s*\(\s*\)",
    "last_block":  r"(gridDim\.[xyz]\s*(\*[^;]*)?-\s*1|num_?blocks?\s*-\s*1|total_?blocks\s*-\s*1)",
    "spin_atomic": r"while\s*\([^;{]*\b(atomicAdd|atomicCAS|atomicOr|atomicExch|atomic_load|ld_acquire|ld\.acquire|load_acquire)\b",
    "spin_volatile": r"while\s*\([^;{]*volatile",
    "ptx_scoped":  r"(ld|st|atom|red)\.(acquire|release|relaxed|acq_rel)\.(gpu|sys)|fence\.(acq_rel|sc)\.gpu",
    "cuda_atomic_ref": r"cuda::atomic(_ref)?\b|cuda::std::atomic|memory_order_(acquire|release)",
    "semaphore":   r"[Ss]emaphore|GenericBarrier|cutlass::Barrier|arch::NamedBarrier.*grid",
    "triton_spin": r"while\s+tl\.atomic_(cas|xchg|add|or)|tl\.atomic_cas\(",
}
RX = {k: re.compile(v) for k, v in PAT.items()}

def flags(code):
    return sorted(k for k, r in RX.items() if r.search(code or ""))

# Candidate = something only cross-block sync needs: a grid barrier, a spin loop on a global value,
# a gpu-scope ordered access, a semaphore, or a device fence next to a last-block test.
def candidate(f):
    s = set(f)
    return bool(s & {"grid_sync", "spin_atomic", "spin_volatile", "ptx_scoped", "cuda_atomic_ref", "semaphore", "triton_spin"}) \
        or {"threadfence", "last_block"} <= s

if __name__ == "__main__":
    for a in sys.argv[1:]:
        for p in ([pathlib.Path(a)] if pathlib.Path(a).is_file() else sorted(pathlib.Path(a).rglob("*"))):
            if p.is_file():
                f = flags(p.read_text(errors="ignore"))
                if candidate(f):
                    print(p, ",".join(f))
