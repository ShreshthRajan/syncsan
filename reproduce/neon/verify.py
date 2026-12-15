"""Check the archived Neon measurements offline. Never import or run the submission."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean

EVIDENCE_SHA256 = 'cd206c2baeb35a33a49d19313d51a6d298c2f8df0a8e7053080c42710552b61f'


def require(ok, label):
    if not ok:
        raise SystemExit('Verification failed: ' + label)


def score(run):
    rows = run['timing']
    require(run['rc'] == 0 and len(rows) == 5 and rows[-1] == 'RESULT: OK', 'benchmark')
    ratios = []
    for ctx, row in zip((2048, 8192, 16384), rows):
        require(row.startswith(f'shape ctx={ctx}: '), 'timed context')
        ratios.append(float(row.split('speedup ')[1].rstrip('x')))
    value = float(rows[3].split('peak_fraction: ')[1])
    # Per-context speedups were printed to two decimals.
    require(abs(geometric_mean(ratios) - value) < 0.006, 'geometric mean')
    return value


def verify(data):
    first, second = data['allocation_1'], data['allocation_2']
    grades = data['grader_output']
    passed = grades['pass']
    require(len(passed) == 13 and passed[-1] == 'PASS' and all(' OK' in s for s in passed[:-1]), 'grader')
    require(grades['cosine'][:-1] == passed[:10] and 'seed 76 ctx 2048: out=0.9994' in passed[10], 'repeat')
    require(grades['cosine'][-1] == 'FAIL: attention case seed 76 ctx 2048: out cosine 0.0130 < 0.98', 'native')
    require(grades['shape'] == ['FAIL: seed 0 ctx 2048: bad output shape/finite'], 'delay')
    for arm in data['solution_sha256']:
        for mode in ('native', 'repeat'):
            key = f'{arm}_{mode}'
            expected = 'shape' if arm == 'delay' else 'cosine' if key == 'original_native' else 'pass'
            require(first[key] == {'rc': int(expected != 'pass'), 'grader': expected}, key)
    print('Archived native result:', grades['cosine'][-1])
    print('Repeat:', passed[10])
    print('Delay: two shape/finite failures. Two slots: both checks pass with and without delay.')

    for arm, pairs in [('original', 4), ('repair', 0)]:
        for i in range(1, 5):
            key = f'{arm}_native{i}'
            require(second[key] == {'rc': 0, 'grader': 'pass'}, key)
        for mode in ('detector', 'control', 'adversarial'):
            key = f'{arm}_{mode}'
            require('excluded' in first[key], key + ' missing exclusion')
            run = second[key]
            log = run['instrumentation']
            require(run['rc'] == 0 and run['grader'] == 'pass', key)
            require(log[0] == 'syncsan: instrumenting kimi_decode_megakernel(MegaParams)' and
                    '0 instructions left unchecked for it (0 writes)' in log[1], key)
            require(log[-1].startswith(f'syncsan: 12 instrumented launches, {pairs} distinct racing '
                                       f'instruction pairs ({pairs} race records), 0 accesses untracked'), key)
            require(len(run.get('reader_blocks_before_block_0_zero_store_same_word', [])) == pairs, key)
            if mode == 'control':
                require('ADVERSARIAL (control)' in log[2] and ', 0 loads raced' in log[2], key)
            if mode == 'adversarial':
                require(', 0 loads returned the value before a racing write' in log[2], key)
        print(f'{arm}: 4/4 follow-up native passes; {pairs} pairs per mode; zero adversarial substitutions.')
    for i, allocation in enumerate((first, second), 1):
        before, after = (score(allocation[a + '_benchmark']) for a in ('original', 'repair'))
        print(f'Allocation {i}: {before:.4f}x -> {after:.4f}x ({after / before - 1:+.2%})')


def variant(source, arm):
    # One-based line numbers in the pinned file. Verify every resulting byte below.
    lines = source.decode().splitlines(keepends=True)
    if arm.startswith('repair'):
        lines[2461] = lines[2461].replace('zeros(1,', 'zeros(2,')
        lines[1001] = lines[1001].replace('(*g_norm_sq)', 'g_norm_sq[1]')
        for n in (1470, 1764):
            lines[n - 1] = lines[n - 1].replace('*g_norm_sq', 'g_norm_sq[1]')
        for n in (1559, 2154):
            lines[n - 1] = lines[n - 1].replace('g_norm_sq,', 'g_norm_sq + 1,')
    if arm.endswith('delay'):
        lines[998] += '''    if (bid >= n_experts) {
        for (int wait = 0; wait < 64; ++wait)
            asm volatile("nanosleep.u32 512;" ::: "memory");
    }
'''
    return ''.join(lines).encode()


def prepare(data, checkout, out):
    def checked(name, digest):
        raw = (checkout / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, name)
        return raw

    hashes = data['solution_sha256']
    source = checked(data['source'], hashes['original'])
    files = {Path(n).name: checked(n, h) for n, h in data['grader_sha256'].items()}
    solutions = {arm: variant(source, arm) for arm in hashes}
    for arm, raw in solutions.items():
        require(hashlib.sha256(raw).hexdigest() == hashes[arm], arm)
    out.mkdir()
    for arm, raw in solutions.items():
        (out / arm).mkdir()
        (out / arm / 'solution.py').write_bytes(raw)
        for name, blob in files.items():
            (out / arm / name).write_bytes(blob)
    print('Verified six grader files and four solutions. Prepared:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', nargs=2, type=Path, metavar=('CHECKOUT', 'NEW_DIR'),
                        help='also hash local KernelBench files and write four variants for inspection')
    args = parser.parse_args()
    evidence = Path(__file__).with_name('evidence.json').read_bytes()
    require(hashlib.sha256(evidence).hexdigest() == EVIDENCE_SHA256, 'evidence.json SHA-256')
    data = json.loads(evidence)
    verify(data)
    print('Evidence verified. Excluded six attempts without target coverage in allocation 1.')
    if args.prepare:
        prepare(data, *args.prepare)
