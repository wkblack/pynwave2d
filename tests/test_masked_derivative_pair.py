"""Both derivative stencils need exactly two entries with BHMask enabled."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bssn"))
try:
    import solver
finally:
    sys.path.pop(0)

PAIR = '["JT4","ME6"]'


class TestMaskedPair(unittest.TestCase):
    def run_config(self, directory, d1, d2, masked):
        d = Path(directory)
        p = d / "params.toml"
        p.write_text(
            'Nx=80\nNt=2\nNGhost=3\nXmin=-20.0\nXmax=20.0\ncfl=0.1\neta=2.0\n'
            f'D1={d1}\nD2={d2}\nBHMask={masked}\nMass=1.0\n'
            'collapsed_lapse=true\ninitial_data="Puncture"\n'
            f'output_interval=2\nprint_interval=1\noutput_dir="{d / "out"}"\n'
        )
        with contextlib.redirect_stdout(io.StringIO()):
            solver.main(p)
        return {f.name: f.read_bytes() for f in (d / "out_0").iterdir()}

    def test_required_pair_for_both_derivatives(self):
        for bad in ('"JT4"', '[]', '["JT4"]', '["JT4","ME6","JT6"]'):
            for name, d1, d2 in (("D1", bad, PAIR), ("D2", PAIR, bad)):
                with self.subTest(name=name, value=bad), tempfile.TemporaryDirectory() as directory:
                    with self.assertRaisesRegex(TypeError, f"{name} must be a list of two operators for BHMask"):
                        self.run_config(directory, d1, d2, "true")
                    self.assertFalse((Path(directory) / "out_0").exists())

    def test_masked_pairs_and_unmasked_scalars_still_run(self):
        for masked, value in (("true", PAIR), ("false", '"E642"')):
            with self.subTest(masked=masked), tempfile.TemporaryDirectory() as directory:
                files = self.run_config(directory, value, value, masked)
                self.assertIn("bssn_0002.curve", files)
                self.assertIn("bssn_constraints.dat", files)


if __name__ == "__main__":
    unittest.main()
