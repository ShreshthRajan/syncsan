"""CPU checks for syncsan demo. Run with the built wheel installed."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from syncsan import __version__, demo
from syncsan.cli import SRC, tool_path


def run_output(pairs):
    text = ("syncsan: RACE (write then read)\n" if pairs else "")
    text += (f"syncsan: 1 instrumented launches, {pairs} distinct racing instruction pairs "
             f"({pairs} race records), 0 accesses untracked (shadow full)\n"
             "sum = 32896 (expected 32896): correct\n")
    return subprocess.CompletedProcess([], 0, text)


class Demo(unittest.TestCase):
    def test_package(self):
        self.assertEqual((SRC.parent / "handoff.cu").read_bytes(),
                         (Path(__file__).resolve().parents[1] / "examples/handoff.cu").read_bytes())
        self.assertIn(__version__, tool_path().parts)

    def test_bad_runs(self):
        text = run_output(0).stdout
        for output in ("", text + text, text.replace("1 instrumented", "0 instrumented"),
                       text.replace("0 accesses", "10 accesses"), text.split("sum =")[0],
                       text + "syncsan: WARNING: lost tracking"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                demo.check_result(subprocess.CompletedProcess([], 0, output), fixed=True)
        with self.assertRaises(ValueError):
            demo.check_result(subprocess.CompletedProcess([], 139, text), fixed=True)
        for pairs in (0, 1):
            with self.assertRaises(ValueError):
                demo.check_result(run_output(pairs), fixed=bool(pairs))

    @patch.object(demo, "build")
    @patch.object(demo.subprocess, "check_output", return_value="9.0\n9.0\n")
    @patch.object(demo.subprocess, "run", side_effect=[None, run_output(1), None, run_output(0)])
    def test_both_builds(self, run, smi, build):
        with patch.dict(os.environ, SYNCSAN_KERNEL="other"), redirect_stdout(io.StringIO()):
            self.assertEqual(demo.demo(None), 0)
        build.assert_called_once_with("90")
        first, original, second, fixed = run.call_args_list
        self.assertIn("-arch=sm_90", first.args[0])
        self.assertNotIn("-DFIXED", first.args[0])
        self.assertIn("-DFIXED", second.args[0])
        for call in (original, fixed):
            self.assertNotIn("SYNCSAN_KERNEL", call.kwargs["env"])
            self.assertEqual(call.kwargs["env"]["LD_PRELOAD"], str(tool_path().resolve()))

    @patch.object(demo.subprocess, "check_output", return_value="8.0\n9.0\n")
    def test_mixed_devices(self, smi):
        with self.assertRaisesRegex(ValueError, "--arch"):
            demo.detect_arch()


if __name__ == "__main__":
    unittest.main()
