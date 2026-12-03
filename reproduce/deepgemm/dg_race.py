"""DeepGEMM PR #343 repro: run the SM90 k-grouped contiguous FP8 GEMM (the weight-gradient kernel) on the shape the PR
adds, (num_groups 8, m 768, n 2048, k ~128 per group), on fixed inputs, R times, and report how often the output differs
from the first run's, bit for bit, and the worst diff against the reference.

    python dg_race.py TESTS_DIR R [all]

TESTS_DIR holds DeepGEMM's tests/generators.py (from the PR head, which adds the shape). With `all`, every SM90 shape of
enumerate_k_grouped_contiguous runs (the first shape's group sizes come out as in the test, from seed 0).
"""
import random
import sys

import torch

sys.path.insert(0, sys.argv[1])
import deep_gemm  # noqa: E402
from deep_gemm.testing import calc_diff  # noqa: E402
from generators import enumerate_k_grouped_contiguous, generate_k_grouped_contiguous  # noqa: E402

R = int(sys.argv[2])
everything = len(sys.argv) > 3 and sys.argv[3] == "all"
torch.manual_seed(0)
random.seed(0)
for num_groups, m, n, major_a, major_b, real_ks, aligned_ks, _, gran_k, k_alignment, psum in enumerate_k_grouped_contiguous(torch.float8_e4m3fn):
    if not everything and (num_groups, m, n) != (8, 768, 2048):
        continue
    total_k, a, b, c, d, ref_d, layout, _ = generate_k_grouped_contiguous(num_groups, m, n, major_a, major_b, aligned_ks, use_ue8m0=False, gran_k=gran_k)
    c0 = c.clone()
    first, distinct, worst_vs_first, worst_diff, norms = None, [], 0.0, 0.0, []
    for i in range(R):
        d.copy_(c0)
        deep_gemm.k_grouped_fp8_gemm_nt_contiguous(a, b, d, aligned_ks, layout, d, recipe=(1, 1, gran_k), use_psum_layout=False)
        torch.cuda.synchronize()
        out = d.clone()
        norms.append(out.norm().item())
        worst_diff = max(worst_diff, calc_diff(out, ref_d))
        if first is None:
            first = out
        worst_vs_first = max(worst_vs_first, (out - first).abs().max().item())
        if not any(torch.equal(out, x) for x in distinct):
            if len(distinct) < 64:
                distinct.append(out)
    print(f"shape groups={num_groups} m={m} n={n} total_k={total_k} ks={aligned_ks}: runs {R}, distinct outputs {len(distinct)}"
          f"{'+' if len(distinct) == 64 else ''}, max |out - first| {worst_vs_first:.4g}, worst calc_diff {worst_diff:.3g}"
          f" (test asserts < 0.001), norm min {min(norms):.4f} max {max(norms):.4f}", flush=True)
