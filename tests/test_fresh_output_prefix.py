"""The BSSN CLI must not mix files from different launches."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(os.environ.get("BSSN_TEST_ROOT", Path(__file__).resolve().parents[1]))
PARAMS = """
Nx=80
Nt=4
NGhost=3
Xmin=-20.0
Xmax=20.0
cfl=0.1
eta=2.0
D1="E642"
D2="E642"
BHMask=false
Mass=1.0
collapsed_lapse=true
initial_data="Puncture"
print_interval=1
"""


class FreshOutputTests(unittest.TestCase):
    def test_refuses_same_endpoint_with_changed_snapshot_cadence(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            par = work / "params.toml"
            prefix = work / "runs" / "out"
            output = prefix.with_name("out_0")

            def run(interval):
                par.write_text(PARAMS + f'output_interval={interval}\noutput_dir="{prefix}"\n')
                return subprocess.run(
                    [sys.executable, str(ROOT / "bssn" / "solver.py"), str(par)],
                    text=True, capture_output=True, timeout=45,
                )

            first = run(2)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertTrue((output / "bssn_0002.curve").is_file())
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            rejected = run(3)
            self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
            self.assertIn("Choose a fresh output_dir", rejected.stderr)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
