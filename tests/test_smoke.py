# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "bach-bwv849-prelude.song"


class SmokeTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "song16", *args],
            capture_output=True, text=True, cwd=ROOT)

    def test_dryrun_sample_passes(self):
        r = self.run_cli("dryrun", str(SAMPLE))
        self.assertEqual(0, r.returncode, r.stderr[-500:])
        self.assertNotIn("internal_error", r.stdout)

    def test_optional_library_message(self):
        r = self.run_cli("library", "--figures")
        self.assertEqual(2, r.returncode)
        self.assertIn("任意の追加パッケージ", r.stderr)


if __name__ == "__main__":
    unittest.main()
