# A grid-barrier race in Lucebox's Qwen3.5-0.8B megakernel

[Lucebox](https://github.com/Luce-Org/lucebox)'s decode megakernel (`optimizations/megakernel`, a70ab3c, BF16, sm_90)
runs a decode step of Qwen3.5-0.8B in one kernel, `decode_kernel`, and separates its phases with a software grid
barrier, `AtomicGridSync::sync` (`kernel.cu:144-162`). The barrier's waiters have no acquire under the PTX memory
model. The arrivers release correctly, with a fence and then `atomicAdd(counter)` (`:151`). The waiters spin on
`volatile *generation` (`:157`) with no fence after the spin, so their later reads are not ordered after the other
blocks' writes.

**Correction (Nov 29).** An earlier version of this write-up, and of issue #1075, also called the counter reset a race:
the last arriver resets the counter with a plain store, `*counter = 0` (`:153`), before its fence. It is not a race. The
last arriver's `atomicAdd(counter)` returned `nblocks - 1`, so it observed every other block's `atomicAdd` through the
read-modify-write chain, and the reset follows it in program order on the same word. That puts the reset after every
other arrival in causality order (PTX ISA 8.9.5: observation order followed by base causality order) and in coherence
order. The next phase's arrivals are ordered after the reset by the last arriver's `fence; atomicAdd(generation)`
release and the waiters' acquire. Dartagnan (PTX 6.0 and 7.5 models) forbids the stale outcome in both the same-phase
and next-phase litmus tests ([`litmus/L_reset_samephase.litmus`](../../litmus/L_reset_samephase.litmus), [`L_reset_nextphase`](../../litmus/L_reset_nextphase.litmus)). syncsan 0.10.5 and earlier reported the reset
(one pair per barrier site) because it had no rule for a thread's own RMW ordering its later accesses to the same word;
0.10.6 fixes that, and the case is a known-answer test (`grid_reset_plain`).

## Results

H100, 8 greedy tokens of "The capital of France is":

| Build | Mode | Racing pairs | Output |
|---|---|---|---|
| a70ab3c | native | | " Paris.\nThe capital of France is", the same as Hugging Face; bitwise repeatable |
| a70ab3c | syncsan | 107 | |
| a70ab3c | adversarial | | "_x offID干的目nung)Ventas" (another run: " costftenVEDingssienneszatccion的那样"), wrong at all 8 steps |
| a70ab3c | control | | bitwise equal to native |
| fence after the spin | adversarial | 9 with 0.10.5, all on the reset and all false (see the correction above); 0.10.6 reports 0 on a copy of the fixed barrier | bitwise equal to native |

About 98 pairs come from the missing acquire: almost every matvec, DeltaNet and attention output is read by another
block after a barrier. Examples are `:335` against `:490`, `:502`, `:514` and `:525`; `:582` against `:593`; `:734` and
`:753` against `:764`; `:372` against `:609` and `:779`; and the in-place RoPE writes at `:522` and `:525` against the q
stores.

## Fix

Add `fence.acq_rel.gpu` (the file's `GPU_MEMORY_FENCE()`) after the generation spin. The reset needs no change.
[reproduce/luce/patch_sync.py](../../reproduce/luce/patch_sync.py) makes the change (`acquire`; its `reset` and `both`
options also turn the reset into `atomicExch`, which is harmless but not needed).

## On hardware

2,000 native decodes of 16 tokens on an H100 gave the same tokens and bitwise-identical hidden states every time, in the
original and the fixed build, so the race has not shown up on hardware. A step took 1,235 µs in the original and 1,254
µs with the fix, timed from Python, one run each on separate H100s, which is within the spread of one run. `modal run
reproduce/modal/luce.py --modes stress --ntok 16` reruns it (add `--fixed both`).

The same holds on a GeForce RTX 5090 (Blackwell, sm_120), the class of GPU Lucebox is written for. 20,000 native decodes
of 16 tokens were all identical. syncsan 0.9 reports 72 racing pairs there, all between blocks at the handoffs above
(0.8 reported 46; the added pairs are the write-after-read side of the same missing acquire, which block-level clocks
hid). Adversarial mode gives wrong tokens at 16 of 16 steps, every substituted word was last written by an access of the
same width (4-byte stores and loads), and syncsan left no write unchecked, so each substituted value is one the PTX
model allows, given the orderings syncsan models and matching element types. The control is bitwise equal to native.
With the acquire fix and an `atomicExch` reset (syncsan 0.8) syncsan reports 0 pairs and the adversarial output is bitwise equal to native.

A NaN canary in the five scratch buffers before every step (`reproduce/luce/canary.py`, RTX 5090, 1,000 decodes of 16
tokens) was read in 0 decodes of the original and 0 of the fixed build; a control build with the grid-barrier wait removed
read it in 20 of 20 decodes, so the test can fire (`results/luce/canary_rtx5090_20261124`).

## Run settings

`SYNCSAN_SHARED=0`, `SYNCSAN_KERNEL=decode_kernel` and `SYNCSAN_SKIP_OPS==LDG.E.NA.128`, which leaves the weight loads
(`load_128bit`) unchecked. Weights are never written during decode, so skipping them can hide no race in the
activations. With the weight loads checked, one token took 1,099 s and the shadow table overflowed with weight words.
`lm_head_kernel` was not checked; its waiter does have `__threadfence()` after the spin.
[reproduce/modal/luce.py](../../reproduce/modal/luce.py) reruns the table (`--fixed acquire` and `--fixed both` for the
last two rows).
