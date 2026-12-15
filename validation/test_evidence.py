"""CPU regressions for the GPU evidence pipeline: python3 -m unittest test_evidence."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import compare


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="syncsan-evidence-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tsv = self.root / "test.tsv"
        self.release = (compare.ROOT / "runs/h100_0.11.tsv").read_text()
        self.test = "mp_sys_scope"
        self.row = next(l for l in self.release.splitlines() if l.startswith(self.test + "\tsyncsan\t"))

    def check(self, expected):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exc:
            compare.check(self.tsv)
        self.assertEqual(exc.exception.code, expected)

    def test_release(self):
        self.tsv.write_text(self.release)
        self.check(0)
        oracle = compare.dartagnan()
        rows = compare.runs(self.tsv)
        self.assertEqual(len(rows), 81)
        self.assertEqual(sum(compare.verdict(t, r) == compare.norm(oracle[t]['7.5'])
                             for t, r in rows.items()), 78)

    def test_invalid_detector_rows(self):
        oc = self.row.split("\t")[-1]
        for n, rc, output, reason in [(-1, 139, '', 'exit 139'), (-1, 0, oc, 'no instrumentation'),
                                      (0, 124, oc, 'exit 124'), (0, 0, '', 'missing outcome'),
                                      (0, 0, 'x=1', 'incomplete outcome'),
                                      (0, 0, oc + ' SPIN_TIMEOUT', 'spin timeout')]:
            with self.subTest(reason=reason):
                bad = f'{self.test}\tsyncsan\t{n}\t{rc}\t{output}'
                self.tsv.write_text(self.release.replace(self.row, bad))
                self.check(1)
                self.assertEqual(compare.verdict(self.test, compare.runs(self.tsv)[self.test]), reason)

    def test_missing_mode_or_known_gap(self):
        for name, mode in [(self.test, 'control'), ('smem_flag_no_acquire', 'syncsan')]:
            self.tsv.write_text(''.join(l for l in self.release.splitlines(True)
                                        if not l.startswith(f'{name}\t{mode}\t')))
            self.check(1)

    def test_duplicate(self):
        self.tsv.write_text(self.release + self.row + '\n')
        with self.assertRaises(ValueError):
            compare.runs(self.tsv)

    def test_table_excludes_crash(self):
        self.tsv.write_text(f'{self.test}\tsyncsan\t-1\t139\t\n')
        shutil.copy(compare.ROOT / 'dartagnan.tsv', self.root)
        with patch.object(compare, 'ROOT', self.root), contextlib.redirect_stdout(io.StringIO()):
            compare.table([self.tsv])
        text = (self.root / 'AGREEMENT.md').read_text()
        self.assertIn('1 invalid, 80 missing', text)
        self.assertIn('exit 139', text)
        self.assertNotIn('clean (-1)', text)

    def stub(self, name, body):
        f = self.root / name
        f.write_text('#!/bin/bash\n' + body + '\n')
        f.chmod(0o755)

    def shell(self, script, **env):
        args = ['sm_90'] if script.name == 'run_tests.sh' else ['fake.so', str(self.tsv), '90']
        return subprocess.run(['bash', str(script), *args],
                              cwd=self.root, capture_output=True, text=True,
                              env={**os.environ, 'PATH': str(self.root) + os.pathsep + os.environ['PATH'], **env})

    def test_suite_runner(self):
        script = self.root / 'run_syncsan.sh'
        shutil.copy(compare.ROOT / script.name, script)
        (self.root / 'tests.json').write_text(json.dumps([compare.META[self.test]]))
        self.stub('nvcc', 'exit "${BUILD_RC:-0}"')
        self.stub('timeout', 'echo "syncsan: $COUNT instrumented launches, 0 distinct racing instruction pairs"\n'
                             'echo "OUTCOME mp_sys_scope P1:r0=1 P1:r1=1 x=1 f=1"')
        self.assertNotEqual(self.shell(script, BUILD_RC='1', COUNT='1').returncode, 0)
        self.assertFalse(self.tsv.exists())
        for count in ('0', '1'):
            result = self.shell(script, COUNT=count)
            self.assertEqual(result.returncode, int(count == '0'), result.stderr)
            self.assertEqual(compare.runs(self.tsv)[self.test]['syncsan']['n'], int(count) - 1)

    def test_known_answer_harness(self):
        tests = self.root / 'tests'
        tests.mkdir()
        script = tests / 'run_tests.sh'
        shutil.copy(compare.ROOT.parent / 'tests' / script.name, script)
        for cmd in ('cmake', 'nvcc'):
            self.stub(cmd, 'exit 0')
        self.stub('timeout', 'echo "case ${!#} done, out[0] = 1"\n'
                             'echo "syncsan: $COUNT instrumented launches, 0 distinct racing instruction pairs"\n'
                             'exit "$CHILD_RC"')
        for count, rc in [('0', '0'), ('1', '139'), ('1', '0')]:
            result = self.shell(script, COUNT=count, CHILD_RC=rc)
            # This fake child always reports zero races. Only the successful
            # instrumented child may pass a clean, nc-strict or control check.
            for label in ('cross_warp_barrier', 'nc-strict plain_after_acquire', 'adversarial=control adv_mp_relaxed'):
                self.assertEqual('PASS ' + label in result.stdout, (count, rc) == ('1', '0'))


if __name__ == '__main__':
    unittest.main()
