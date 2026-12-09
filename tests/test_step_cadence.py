"""Exercise cadence validation through the same TOML entry point as users."""
import csv
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StepCadenceTest(unittest.TestCase):
    def config_text(self, output, printing, level, directory):
        return (
            'Nx=80\nNt=4\nNGhost=3\nXmin=-20.0\nXmax=20.0\ncfl=0.1\n'
            'eta=2.0\nD1="E642"\nD2="E642"\nBHMask=false\nMass=1.0\n'
            'collapsed_lapse=true\ninitial_data="Puncture"\n'
            f'output_interval={output}\nprint_interval={printing}\n'
            f'output_dir="{directory / "out"}"\nlevel={level}\n'
        )

    def assert_invalid(self, output, printing, expected_error):
        sys.path.insert(0, str(ROOT / "bssn"))
        try:
            import solver
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            config = d / "params.toml"
            config.write_text(self.config_text(output, printing, 0, d))
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, expected_error):
                    solver.main(config)
            self.assertFalse((d / "out_0").exists())

    def run_case(self, output, printing, level):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            config = d / "params.toml"
            config.write_text(self.config_text(output, printing, level, d))
            run = subprocess.run(
                [sys.executable, str(ROOT / "bssn" / "solver.py"), str(config)],
                capture_output=True, text=True, timeout=30,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )
            out = d / f"out_{level}"
            curves = {p.name: p.read_bytes() for p in out.glob("*.curve")}
            diagnostics = list(out.glob("bssn_constraints.dat"))
            if diagnostics:
                with diagnostics[0].open(newline="") as file:
                    rows = list(csv.reader(file))
            else:
                rows = []
            return run, out.exists(), curves, rows

    def test_rejects_non_step_values_before_output(self):
        for bad in ("2.1", "nan", "inf", "true", '"2"', "0", "-2"):
            for key, output, printing in (
                ("output_interval", bad, "1"),
                ("print_interval", "4", bad),
            ):
                with self.subTest(key=key, value=bad):
                    self.assert_invalid(
                        output, printing, f"{key} must be a positive whole number of steps"
                    )

    def test_equal_exact_floats_preserve_output_at_both_levels(self):
        for level, steps in ((0, (0, 2, 4)), (1, (0, 4, 8))):
            with self.subTest(level=level):
                expected_names = {f"bssn_{i:04d}.curve" for i in steps}
                a, _, curves_a, rows_a = self.run_case("2", "2", level)
                b, _, curves_b, rows_b = self.run_case("2.0", "2.0", level)
                self.assertEqual(a.returncode, 0, a.stderr)
                self.assertEqual(b.returncode, 0, b.stderr)
                self.assertEqual(set(curves_b), expected_names)
                self.assertEqual(curves_a, curves_b)
                self.assertEqual(len(rows_b), 4)
                self.assertEqual(rows_a, rows_b)

    def test_rejects_output_interval_below_print_interval(self):
        self.assert_invalid("1", "2", "output_interval must be at least print_interval")


if __name__ == "__main__":
    unittest.main()
