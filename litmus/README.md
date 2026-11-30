# PTX litmus tests

Checked with [Dartagnan](https://github.com/hernanponcedeleon/Dat3M) (Dat3M 4.5.0) on its PTX 6.0 and 7.5 models:

```
java -jar dartagnan/target/dartagnan.jar cat/ptx-v7.5.cat TEST.litmus --target=ptx --property=program_spec
```

For an `exists` test, PASS means the outcome is allowed and FAIL means the model forbids it. Both models agree on every
test here.

| Test | Asks | Verdict |
|---|---|---|
| `L_reset_samephase` | Lucebox's barrier: can the last arriver's plain counter reset be ordered before another block's `atomicAdd` of the same phase? | forbidden |
| `L_reset_nextphase` | can the next phase's `atomicAdd` read the counter's value from before the reset? | forbidden |
| `S_samephase_otherthread`, `S_nextphase_nofence` | sanity checks: the reset by a thread that observed nothing, and the next phase with no fence | allowed |
| `A_*`, `B_*`, `H_*` | Merrill's GlobalBarrier (GaloisGPU): `A_sc_*` and `B_fix_*` forbidden, `A_acqrel`, `A_sc_ctaobsfence`, `B_orig_*` and `H_nohub` allowed | |
