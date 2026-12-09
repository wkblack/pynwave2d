"""Regressions for horizon root finding and recovery after a failed search.

Run: python -m unittest discover -s tests -p test_bssn_horizon.py -v
BSSN_TEST_ROOT optionally selects an unmodified source tree as a baseline.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(os.environ.get("BSSN_TEST_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / 'bssn'), str(ROOT)]
import bssneqs as b
import solver
from nwave.explicitderivs import ExplicitFirst642_1D
from nwave.grid import Grid1D

CONFIG = """Nx=80
Nt=2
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
output_interval=1
print_interval=1
bhmask_outer_radius=15.0
"""


class HorizonTests(unittest.TestCase):
    def test_horizon_roots(self):
        x = np.linspace(-2, 2, 17)
        for root in (0.5, 0.51, -0.5, -0.51):
            lo, hi = (0.1, 1.5) if root > 0 else (-1.5, -0.1)
            self.assertAlmostEqual(b.find_ah_zero(x - root, x, lo, hi), root)
        self.assertAlmostEqual(b.find_ah_zero((x - 0.5) * (x - 1.), x, 0.1, 1.5), 1.)
        self.assertIsNone(b.find_ah_zero(np.ones_like(x), x, 0.1, 1.5))
        self.assertIsNone(b.find_ah_zero(x - 0.5, x, 0.6, 1.5))

    def test_partial_bracket_cells_on_both_radial_sides(self):
        for h in (0.125, 0.0625, 0.03125):
            x = np.arange(-4., 4. + h, h)
            lo, hi = 1. + 0.25 * h, 3. + 0.75 * h
            cases = (
                (1. + 0.125 * h, False),  # crossing in the cell, below lo
                (lo, True),
                (1. + 0.5 * h, True),
                (2., True),            # exact nodal hit
                (3. + 0.5 * h, True),  # crossing in the cell containing hi
                (hi, True),
                (3. + 0.875 * h, False),
            )
            for sign in (1., -1.):
                for bounds in ((sign * lo, sign * hi), (sign * hi, sign * lo)):
                    for root, in_interval in cases:
                        with self.subTest(h=h, bounds=bounds, root=sign * root):
                            got = b.find_ah_zero(sign * x - root, x, *bounds)
                            if in_interval:
                                self.assertIsNotNone(got)
                                self.assertAlmostEqual(got, sign * root)
                            else:
                                self.assertIsNone(got)
                radius = sign * x
                f = np.where(radius < 2.5, 2. - radius, radius - (3. + 0.5 * h))
                self.assertAlmostEqual(b.find_ah_zero(f, x, sign * lo, sign * hi),
                                       sign * (3. + 0.5 * h))

    def test_partial_bracket_without_an_interior_node(self):
        x = np.array([0., 0.2, 0.5, 1.1, 1.6, 2.])
        got = b.find_ah_zero(x - 1.25, x, 1.2, 1.4)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got, 1.25)
        self.assertIsNone(b.find_ah_zero(x - 1.15, x, 1.2, 1.4))

    def test_finite_support_and_nodal_hits(self):
        x = np.array([0., 1., 2.])
        self.assertEqual(b.find_ah_zero(np.array([np.nan, 0., np.inf]), x, 0., 2.), 1.)
        self.assertEqual(b.find_ah_zero(x - 2., x, 0., 2.), 2.)
        self.assertEqual(b.find_ah_zero(x, x, 0., 0.), 0.)
        # A finite sign-changing cell may be used, but NaN and Inf cannot
        # form a bracket (including when they appear to straddle zero).
        f = np.array([np.nan, -1., 0.5])
        self.assertAlmostEqual(b.find_ah_zero(f, x, 0., 2.), 5. / 3.)
        for f in ([-1., np.inf, 1.], [-np.inf, 1., 2.]):
            self.assertIsNone(b.find_ah_zero(np.array(f), x, 0., 2.))
        for value in (np.finfo(float).max, 1.e-310):
            self.assertAlmostEqual(
                b.find_ah_zero(np.array([-value, value]), x[:2], 0., 1.), 0.5)
        self.assertIsNone(b.find_ah_zero(x - 1., x, np.nan, 2.))
        self.assertIsNone(b.find_ah_zero(x - 1., x, 0., np.inf))
        self.assertIsNone(b.find_ah_zero(x - 1., x, -0.5, 2.))
        self.assertIsNone(b.find_ah_zero((x - 1.25)**2, x, 0., 2.))
        self.assertIsNone(b.find_ah_zero((x - 1.25)**2 + 1.e-12, x, 0., 2.))

    def test_native_horizon_search_respects_physical_support(self):
        h = 0.125
        g = Grid1D(dict(Nx=141, Xmin=0.5, Xmax=18., NGhost=3), cell_centered=True)
        g.set_D1(ExplicitFirst642_1D(h))
        eq = b.BSSN(g, 1., 2., True)
        eq.initialize(g, dict(initial_data="Puncture", collapsed_lapse=True))
        r = g.xi[0]
        for field in eq.u:
            field[:] = 0.
        eq.u[eq.U_CHI][:] = eq.u[eq.U_GRR][:] = 1.
        eq.u[eq.U_GTT][:] = r*r

        # Manufactured flat spatial metric and known linear r*Theta+.
        # These samples check the root finder, not the Einstein constraints.
        r0 = 4.067
        lo, hi = r0/4., 4.*r0
        outside_low = (r[np.searchsorted(r, lo) - 1] + lo) / 2.
        inside_upper = (r[np.searchsorted(r, hi) - 1] + hi) / 2.
        last_phys = r[-g.nghost-1]
        cases = (
            (r0, outside_low, False),
            (r0, inside_upper, True),
            (6., 6.3, True),  # nominal upper bound exceeds the domain
            ((last_phys + 2*h)/4., last_phys + h/2., False),  # ghost crossing
            (100., 6.3, False),  # no overlap with the physical nodes
        )
        for guess, root, should_find in cases:
            with self.subTest(guess=guess, root=root):
                eq.u[eq.U_K][:] = 3./r*(1. - (r-root)/2.)
                got, mass, expansion = eq.find_horizon(g, guess)
                np.testing.assert_allclose(expansion[g.nghost:-g.nghost],
                                           (r-root)[g.nghost:-g.nghost], atol=2.e-13)
                if should_find:
                    self.assertIsNotNone(got)
                    self.assertAlmostEqual(got, root)
                    self.assertLessEqual(r[g.nghost], got)
                    self.assertLessEqual(got, last_phys)
                    # The original area readout interpolates r**2, not r.
                    self.assertAlmostEqual(mass, np.sqrt(np.interp(root, r, r*r))/2.)
                else:
                    self.assertIsNone(got)
                    self.assertIsNone(mass)

    def test_horizon_tracking(self):
        good = solver.update_horizon_tracking(0.5, 1., 0.7, 0.)
        self.assertEqual(good, (0.5, 1., 0.5, 0.5))
        failed = solver.update_horizon_tracking(None, None, good[2], good[3])
        self.assertEqual(failed, (0., 0., 0.5, 0.5))
        recovered = solver.update_horizon_tracking(0.51, 1., failed[2], failed[3])
        self.assertEqual(recovered, (0.51, 1., 0.51, 0.51))

    def test_solver_recovers_and_reports_mask(self):
        with tempfile.TemporaryDirectory() as d:
            par = Path(d) / "params.toml"
            par.write_text(CONFIG + f'output_dir="{d}/out"\n')
            # Injected detections: 0.5, then a failure, then 0.51 only if the
            # search guess survived the failure.
            code = """import sys, json
import numpy as np
sys.path[:0] = [sys.argv[1] + '/bssn', sys.argv[1]]
import solver
calls = []
def find(self, g, guess):
    calls.append(float(guess))
    n = len(calls)
    radius = 0.5 if n == 1 else None if n == 2 else 0.51 if guess > 0 else None
    return radius, None if radius is None else 1., np.zeros_like(g.xi[0])
solver.bssn.BSSN.find_horizon = find
solver.main(sys.argv[2])
print('GUESSES=' + json.dumps(calls))
"""
            p = subprocess.run([sys.executable, '-c', code, str(ROOT), str(par)],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            guesses = json.loads(p.stdout.split('GUESSES=')[-1])
            self.assertEqual(guesses, [0.7, 0.5, 0.5])
            with (Path(d) / 'out_0/bssn_constraints.dat').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['horizon_found'] for r in rows], ['True', 'False', 'True'])
            self.assertEqual([float(r['mask_inner_radius']) for r in rows], [0.5, 0.5, 0.51])
            self.assertEqual([float(r['radius_bh']) for r in rows], [0.5, 0., 0.51])


if __name__ == "__main__":
    unittest.main()
