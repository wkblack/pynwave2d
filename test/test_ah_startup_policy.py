"""Run from any directory with the repository's Python test dependencies."""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SOLVER = Path(__file__).resolve().parents[1] / 'bssn' / 'solver.py'


class AnalyticHorizonStartup(unittest.TestCase):
    def run_case(self, domain, policy=None):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = p / 'input.toml'
            cfg.write_text(
                f'Nt = 2\nNx = {round(domain / .025)}\nXmin = 0.0\n'
                f'Xmax = {domain}\nNGhost = 3\ncfl = 0.1\n'
                'Mass = 2.0\ninitial_data = "EddingtonFinkelstein"\n'
                'D1 = "JP6"\nD2 = "JP6"\n'
                'output_interval = 1\nprint_interval = 1\n'
                f'output_dir = "{(p / "output").as_posix()}"\n'
                + ('' if policy is None else f'ah_startup = "{policy}"\n'),
                encoding='utf8',
            )
            output = subprocess.run(
                [sys.executable, str(SOLVER), str(cfg)], capture_output=True,
                check=False, timeout=90, text=True,
            )
            diagnostics = p / 'output_0' / 'bssn_constraints.dat'
            content = diagnostics.read_text() if diagnostics.is_file() else None
            return output, content

    def test_default_equals_explicit_legacy(self):
        implicit, a = self.run_case(3.9)
        explicit, b = self.run_case(3.9, 'legacy')
        self.assertEqual(implicit.returncode, 0, implicit.stderr)
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertEqual(a, b)

    def test_analytic_supported_and_truncated(self):
        output, data = self.run_case(12., 'analytic')
        self.assertEqual(output.returncode, 0, output.stderr)
        rows = list(csv.DictReader(data.splitlines()))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['horizon_found'], 'True')
            self.assertAlmostEqual(float(row['radius_bh']), 4., delta=.001)
        output, data = self.run_case(3.9, 'analytic')
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertIn('AH tracking is unseeded', output.stdout)
        self.assertNotIn('Horizon(s) found', output.stdout)
        rows = list(csv.DictReader(data.splitlines()))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['horizon_found'], 'False')
            self.assertEqual(float(row['mask_inner_radius']), 0.)

    def test_strict_and_invalid_mode(self):
        for mode, message in [('strict','No supported outer horizon'),
                              ('wrong','ah_startup must be')]:
            with self.subTest(mode=mode):
                output, data = self.run_case(3.9, mode)
                self.assertNotEqual(output.returncode, 0)
                self.assertIn(message, output.stderr)
                self.assertIsNone(data)


if __name__ == '__main__':
    unittest.main()
