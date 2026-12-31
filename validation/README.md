# Checking syncsan against the PTX memory model

How often does a detector watching one execution agree with a model checker? Each test is a short program
written once in `suite.py` and generated two ways by `gen.py`:

- `litmus/NAME.litmus`, a PTX litmus test for [Dartagnan](https://github.com/hernanponcedeleon/Dat3M), which checks every
  execution the PTX 6.0 and 7.5 models allow (Dat3M's `cat/ptx-v6.0.cat`, `cat/ptx-v7.5.cat`);
- a kernel in `cuda/suite.cu`, which syncsan runs on a GPU. Litmus thread *i* is a warp of the block its `cta` names;
  lane 0 performs the thread's memory operations and the warp follows its control flow.

`cat/ptx-v*-race.cat` adds the ISA's data-race definition to each model: conflicting accesses that are not morally
strong and not ordered by causality order either way. It treats an atomic read-modify-write as one operation, as the ISA
does (Dartagnan splits it into a read and a write; see the comment in the file). Dartagnan answers *racy* when some
execution has a race, *clean* when none does, and *clean\** when none does within its loop bound (the RMW spin loops it
can't prove terminate; the verdict is the same at bound 8).

Each test also carries the verdict we expected from the model before running anything (`expect`), and `compare.py
check` fails if Dartagnan disagrees with it, so a mistyped test can't pass as a finding about syncsan.

## Running it

```
python gen.py                              # litmus/, cuda/suite.cu, tests.json
./run_dartagnan.sh                         # dartagnan.tsv (Dat3M built; DOCKER=1 runs it in maven:3-eclipse-temurin-25)
./run_syncsan.sh $(syncsan where) run.tsv  # on a GPU: native, syncsan, adversarial and control for every test
python compare.py table run.tsv            # AGREEMENT.md
python compare.py check run.tsv            # exit 1 on any disagreement that isn't a listed known gap
```

## Without a GPU

`tests/replay/` compiles syncsan's GPU callbacks for the CPU and runs litmus programs through them under many interleavings.

```
python3 tests/replay/check.py suite              # these 81 programs
python3 tests/replay/check.py generated          # 6,000 programs from fuzz_litmus.py, a few minutes
```

With 0.12.1, the first reports 36 of 37 racy programs and none of the 44 race-free ones. The miss is `smem_flag_no_acquire`, whose missing acquire
leaves no trace in the compiled code. The second reports all 1,888 racy programs and none of 3,986 race-free ones. Of those, 298 are
race-free only up to the four loop passes Dartagnan unrolled. It reached no verdict on 125 more, and one has no complete execution.
The first 4,000 (seed 13) helped find bugs in syncsan, so they no longer say how it does on new programs. The other 2,000 (seed 19) were generated after the last fix.
The verdicts are in [results/generated](../results/generated/), from
`cat/ptx-v7.5-obs-race.cat`. That model follows the PTX documentation in letting observation order run through a chain of atomics, where Dat3M's takes one step.

This checks the detector's logic. A GPU's timing decides which of these interleavings a real run shows.

[CI](../.github/workflows/validation.yml) regenerates the suite, reruns Dartagnan and checks the committed GPU
snapshot. The GPU itself is not part of CI. Run `python3 -m unittest test_evidence` here for the CPU regressions.

## Which runs are in the table?

The [agreement table](AGREEMENT.md) compares the detector with the PTX 7.5 model. On the H100, both the 0.11.0
release and the detector shipped in 0.11.3 reported 34 of 37 racy cases and none of the 44 negatives. Seven
negatives are bounded. The suite does not cover asynchronous copies. The [change notes](CHANGES_0.11.md)
explain the three misses.

The previous table counted four detector processes that exited 139 as clean. The [old snapshot](https://github.com/ShreshthRajan/syncsan/blob/cb2ccde/validation/runs/h100_0.11.tsv)
came from a failed rerun. It has 74 agreements in 77 valid detector results. `runs/h100_0.11.tsv` now holds
the successful November 30 release run. `runs/latest.tsv` is a copy of `runs/h100_0.11.3.tsv`, the December 13
regression run on an H100 80 GB with driver 620.70.06 and CUDA 13.0.3. All 70 known-answer checks passed
on the same detector build.

`check` requires four rows per test, successful exits and complete outcomes. An instrumented run without a
positive launch count gets -1 in the racing-pairs column. A detector spin timeout invalidates the verdict.
Timeouts in other modes exclude those outcomes from comparison. The December 13 run had three such timeouts.
`table` shows invalid and missing detector results outside the denominator. To reproduce the table:

```bash
python3 compare.py table runs/t4_0.10.5.tsv runs/t4_0.10.6.tsv runs/t4_0.11.tsv runs/h100_0.11.tsv runs/h100_0.11.3.tsv
```

## Adversarial outcomes

The last column uses the T4 0.11 register queries in `dartagnan_adv.tsv`. Dartagnan allowed 19 of the 20
register combinations. These queries don't establish whether a full kernel's numerical result is possible.
`python3 compare.py adv-litmus run.tsv` generates new queries in `litmus_adv/` and replaces any previous queries
there. Use a separate checkout to keep earlier queries.
