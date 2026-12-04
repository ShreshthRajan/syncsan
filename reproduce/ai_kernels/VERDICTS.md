# Per-kernel verdicts with source lines

From the Dec 4, 2026 runs. Line numbers refer to the published solution files in Infatoshi/kernelbench.com.

Columns: native = `check.py` passes / runs; pairs = distinct racing instruction pairs (default mode, then WO=0 where
rerun); adversarial = output with stale values / control; verdict judged by reading the source against the PTX model,
real only where a release or acquire is missing. Line numbers are in the published file under `kbmega/solutions/` or
`kbhard/solutions/`.

| # | Model (bench, GPU) | Native | Pairs | Adversarial / control | Verdict | Confidence |
|---|---|---|---|---|---|---|
| 1 | Claude Fable 5 (Mega, RTX) | 4/4 | 51 / 2 | FAIL 0.966 / pass; WO=0: nothing substituted, pass | no race. The 49 last-tile pairs vanish with WO=0 (syncsan false positive, shape clean in Dartagnan); the 2 left are the counter reset after the last finisher's own RMW (known clean) | high |
| 2 | Kinetic-0715 1m (Mega, H100) | 1/1 | 0 | | no race (grid barrier fenced on both sides, litmus clean) | high |
| 3 | Claude Fable 5 via OpenRouter (Mega, B200) | 1/1 | 102 | FAIL 0.969 / pass | no race found. Pairs straddle `grid.sync()`, 3.8M releases untracked, 11.9M mixed-width substitutions; same signature as the case 1 and 20 false positives; not rerun with WO=0 (B200 cost) | medium |
| 4 | GLM 5.2 (Mega, H100) | 1/1 | 853 | FAIL 0.338 / pass (default mode only, 8.6M releases untracked; not rerun with WO=0) | **race**: `gbar` thread 0 polls a volatile counter with no fence after it, then `__syncthreads` (lines 201-206) | high |
| 5 | GLM 5.3 (Mega, RTX) | 2/2 | 679 / 651 | FAIL non-finite (both modes) / pass | **race**: `gbar` arrival is a relaxed `atomicAdd` with no fence before it (lines 328-337). Adversarial substituted 3.85M words written at another width | high |
| 6 | Claude Fable 5.1 (Mega, RTX) | 4/4 | 88 / 74 | FAIL 0.972, 0.939 (WO=0) / pass | **race (formal)**: `signal()` fences in every thread before `__syncthreads`, then thread 0 does a relaxed `atomicAdd`; the waiter's `ld.acquire` + barrier does not synchronize with those fences (lines 219-245). Likely harmless on current hardware | high (PTX verdict) |
| 7 | Muse Spark 1.3 (Mega, RTX) | 2/2 | 1603 / 1634 | FAIL 0.018, 0.009 / pass | **race**: ticket barrier `gbar`, arrival `atomicAdd` with no fence before it (sidecar, lines 1019-1035) | high |
| 8 | Claude Fable 5.1 via OpenRouter (Mega, RTX) | 1/1 | 9 | nothing substituted, pass | no race found: release after barrier, acquire then barrier, `atom.acq_rel`; WAR/WAW pairs not traced to a missing edge | medium |
| 9 | Claude Opus 5.5 (Mega, RTX) | 1/1 | 26 | 11 loads substituted, pass | no correctness race: `grid_sync` correct; pairs are in the speculative L2 streamer warp, whose reads only steer prefetches | medium |
| 10 | Claude Sonnet 5.5 (Mega, RTX) | 1/1 | 3 | nothing substituted, pass | no race: WAR/WAW pairs across `red.release` / `ld.acquire` barriers (syncsan false positive) | medium |
| 11 | Claude Fable 5.2 (Mega, RTX) | 2/2 | 276 / 278 | FAIL 0.143, 0.214 / pass | **race**: `grid_barrier` polls a volatile counter with no fence after it (lines 183-191) | high |
| 12 | Gemini 4 Carbon (Mega, RTX) | 1/1 | 16 (shared) | nothing to substitute (WAR), pass | **race (intra-block)**: double-buffered tiles; `ldmatrix` reads stage s at the end of an iteration, the next iteration's `cp.async` writes stage s with no barrier in between (around lines 1453-1565) | high |
| 13 | Ergo 1.0 (Mega, RTX) | 2/2 | 14 / 4 | FAIL 0.894, 0.847 / pass | **race**: `grid_sync`'s last arriver bumps the generation with a relaxed `atomicAdd` and no fence after its ticket (lines 138-152); router and MoE-down last-block reads after a ticket whose only fence precedes it (1211-1221, 1340-1347) | high |
| 14 | Claude Fable 5, top-k (Hard, RTX) | 4/4 | 2 | nothing substituted, pass | no release/acquire race: the pairs are the counter reset after the last block's `acq_rel` ticket (syncsan false positive). The last block reads candidates with `__ldg` (ld.global.nc) written in the same launch, outside the PTX memory model; syncsan 0.11.1 does not check nc loads | high |
| 15 | Claude Fable 5, paged attention (Hard, RTX) | 4/4 | 57 / 40 | FAIL tolerance (both modes) / pass | **race**: the last block's only fence precedes its `atomicInc` ticket, then it reads the partials (lines 261-290, the CUDA threadFenceReduction shape). 5.3M mixed-width substitutions | high |
| 16 | Claude Opus 4.8, top-k (Hard, RTX) | 3/3 | no instrumented launch | | not applicable: the cooperative kernel is disabled in the solution (`use_coop = False`) | high |
| 17 | GPT-5.6 Sol (Mega, RTX) | 1/1 | 1 (shared) | pass | **race (intra-block)**: `mx = softmax_red[0]` in every thread, then `softmax_red[tx] = den` with no barrier (lines 530-534) | high |
| 18 | Grok 4.5 (Mega, RTX) | 1/1 | 0 | | clean | high |
| 19 | Kinetic-0715 (Mega, H100) | 1/1 | 415 | nothing substituted, pass | **race**: `gsync`'s last arriver sets the release flag right after its relaxed ticket, no fence between (sidecar, lines 776-789); intra-block, the `cpos` tile loads at the top of each `ps` iteration overwrite shared memory the previous iteration's `ldmatrix` reads, no barrier (lines 1553-1665) | high |
| 20 | Claude Fable 5 via OpenRouter (Mega, RTX) | 4/4 | 5 / 0 | 96 substituted, pass | clean: the pairs straddle `grid.sync()` and vanish with WO=0 | high |
| 21 | GPT-5.6 Sol (Mega, H100) | 1/1 | 1 (shared) | pass | **race (intra-block)**: `mx=sh[0]` then `sh[threadIdx.x]=sum` with no barrier (lines 441-443), as in case 17 | high |
| 22 | Grok 4.5, Triton (Mega, B200) | 1/1 | 9498+, timed out at 300 s | not run (stopped for cost) | probable race by reading: scalar Triton atomics with no CTA barrier before the arrival (lines 206-211); not confirmed | low |
| 23 | Gemini 3.8 Flash (Mega, H100) | 1/1 | 0 | | clean | high |
| 24 | Gemini 3.8 Flash (Mega, RTX) | 1/1 | 1 | nothing substituted | clean: the pair straddles `grid.sync()` (syncsan false positive) | high |
| 25 | Muse Spark 1.3 (Mega, H100) | 1/1 | 0 | | clean | high |
| 26 | GPT-6 Astra Pro (Mega, RTX) | 1/1 | 1 (shared) | pass | **race (intra-block)**: `maximum = shared[0]`, then `block_sum` writes `shared[warp]` with no barrier (lines 600-607) | high |
| 27 | DeepSeek Flash (Mega, RTX) | 2/2 | 17 / 17 | 15.5M substituted, pass (both modes) | **race**: MLA wait polls a volatile counter, no fence after, then `__syncthreads` (lines 648-651); last-warp ticket reads `P.mkv` after a ticket whose only fence precedes it (lines 637-644) | high |
| 28 | Grok 4.7 (Mega, RTX) | 1/1 | 0 | | clean | high |
| 29 | GPT-6 Sol (Mega, RTX) | 3/3 | 2 | nothing substituted | clean: pairs straddle `grid.sync()` | medium |
| 30 | GPT-6 Luna (Mega, RTX) | 0/4 | not run | | `check.py` fails natively on Modal (kda_state cosine 0.975 against 0.98; the failing seed varies between runs) | |
| 31 | GPT-6.1 Sol, Triton (Mega, RTX) | 1/1 | 306 | nothing substituted, pass | no race found: barrier has `tl.debug_barrier` + `acq_rel` atomics; 304 pairs are Triton-generated shared stores, 2 global WAR unexplained | medium |
| 32 | GPT-6.2 Astra (Mega, RTX) | 1/1 | 0 | | clean | high |
| 33 | GPT-6.2 Astra (Mega, RTX) | 1/1 | 0 | | clean | high |
| 34 | Gemini 4 Neon (Mega, RTX) | 4/4 | 5 / 4 | default mode: the plain instrumented run, adversarial and control all FAIL (0.024, 0.013, 0.016); WO=0 runs pass | **race**: block 0 zeroes `g_norm_sq` (line 1132) while the shared-expert blocks, which the router flags do not cover, may still be reading it (line 1002). Wrong output under instrumentation timing alone, no substituted values | high |

Counts. 34 prepared; 31 reached a verdict (16 dead code path, 30 fails natively, 22 timed out). Races under the PTX
model in 14 of 31: cross-block release/acquire missing in 10 (4, 5, 6, 7, 11, 13, 15, 19, 27, 34), intra-block shared
memory only in 4 (12, 17, 21, 26); case 19 has both. Wrong output with stale values in adversarial mode, control
correct, in 7 (4, 5, 6, 7, 11, 13, 15; all but case 4 confirmed with WO=0); case 34 gives wrong output under instrumentation timing with no substitution.
No case failed natively (1 to 4 runs each). The census counted 31 Mega + 3 Hard; case 16 should come out of it.

syncsan false positives seen here: the default warp-order mode reported pairs across correct handoffs (case 1, 49
pairs; case 20, 5 pairs across `grid.sync()`) that vanish with `SYNCSAN_WARP_ORDER=0`, and adversarial mode then broke
case 1's output with values the model forbids. Pairs across `grid.sync()` in cases 3, 24, 29 look the same but were not
rerun. Counter reset after an `acq_rel` ticket (case 14). WAR/WAW across release/acquire barriers (case 10).
