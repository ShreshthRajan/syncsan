# Checking syncsan against the PTX memory model

syncsan claims to report the races the PTX memory model defines. This folder checks that claim test by test: each
test is one small PTX program, written once in `suite.py` and generated two ways by `gen.py`:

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

`colab/` packs a whole GPU run (this suite, the known-answer tests, ptx-puzzles and the claim repros) into a notebook for
Colab's free T4. CI (`.github/workflows/syncsan-validation.yml`) regenerates the suite, reruns Dartagnan and checks the
committed GPU run (`runs/latest.tsv`).

## Adversarial outcomes

For every test where adversarial mode changed the output, `compare.py adv-litmus` writes the observed final registers as
an `exists` clause and Dartagnan says whether the model allows that outcome (`dartagnan_adv.tsv`). syncsan's claim is
that every value it substitutes is one the model allows; this checks it on each test.
