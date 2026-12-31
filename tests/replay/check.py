"""Replay litmus programs through syncsan's device callbacks on the CPU and compare with Dartagnan's verdicts. No GPU needed.

    python3 tests/replay/check.py suite              the 81 programs of validation/litmus
    python3 tests/replay/check.py generated [KIND]   6,000 generated programs, or one kind of them

The programs run many times under different interleavings. A race counts as found when any run reports it. The
callbacks are src/inject_funcs.cu itself, compiled for the CPU; what a real GPU's timing does is outside this test. 24 is the clock mode syncsan runs with by default.
"""
import csv, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
KNOWN = {'smem_flag_no_acquire'}   # see docs/how-it-works.md, Limits


def replay(exe, files, *args):
    chunks = [files[i::16] for i in range(16) if files[i::16]]
    run = lambda c: subprocess.run([exe, *args, *map(str, c)], capture_output=True, text=True, check=True, env={**os.environ, 'SYNCSAN_FLAGDBG': '24'}).stdout
    with ThreadPoolExecutor(4) as pool: texts = list(pool.map(run, chunks))
    rows = [l.split('\t') for t in texts for l in t.splitlines() if not l.startswith('test\t')]
    return {r[0]: int(r[3]) > 0 for r in rows if int(r[2]) > 0}


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'suite'
    with tempfile.TemporaryDirectory() as tmp:
        exe = f'{tmp}/litmus_replay'
        subprocess.run(['c++', '-O2', '-std=c++14', '-w', '-o', exe, str(ROOT / 'tests/replay/litmus_replay.cpp')], check=True)
        if what == 'suite':
            want = {r[0]: r[2] for r in csv.reader(open(ROOT / 'validation/dartagnan.tsv'), delimiter='\t') if r[1] == '7.5'}
            files = sorted((ROOT / 'validation/litmus').glob('*.litmus'))
            got = replay(exe, files, '--preempt', '4', '--tick', '1', '--schedules', '200')
        else:
            rows = [r for f in ('verdicts_seed13.tsv', 'verdicts_seed19.tsv') for r in csv.DictReader(open(ROOT / 'results/generated' / f), delimiter='\t')
                    if len(sys.argv) < 3 or r['kind'] == sys.argv[2]]
            want = {r['test']: r['dartagnan'] for r in rows if r['dartagnan'] != 'none'}
            for k in sorted({r['kind'] for r in rows}):
                subprocess.run([sys.executable, str(ROOT / 'validation/fuzz_litmus.py'), k, *(('19', '2000') if k == 'relay' else ('13', '500')), f'{tmp}/{k}'], check=True, stdout=subprocess.DEVNULL)
            files = sorted(p for p in pathlib.Path(tmp).rglob('*.litmus') if p.stem in want)
            got = replay(exe, files, '--space', 'global', '--preempt', '4', '--tick', '1', '--schedules', '60')
    assert set(want) == set(got), f'{len(set(want) ^ set(got))} programs without a verdict or a finished run'
    racy = [t for t in want if want[t].startswith('racy')]; clean = [t for t in want if not want[t].startswith('racy')]
    missed, false = [t for t in racy if not got[t]], [t for t in clean if got[t]]
    print(f'{len(want)} programs: {len(racy) - len(missed)} of {len(racy)} racy ones reported, {len(false)} of {len(clean)} race-free ones reported')
    for name, l in (('missed', missed), ('false', false)):
        if l: print(f'  {name}:', *sorted(l))
    sys.exit(bool(false or set(missed) - KNOWN))


main()
