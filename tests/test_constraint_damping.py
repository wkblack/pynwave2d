"""Tests for the optional CAHD / CAMD / CCD terms (bssn/constraint_damping.py).

Each term is checked against its flat-space analytic form on a perturbed
flat background, so the coefficients (the factor 4 in CAHD, the 2/3 and the
spherical connection terms in CAMD, the conformal divergence in CCD) are
pinned, not just exercised.

Run: python -m unittest discover -s tests -p test_constraint_damping.py -v
"""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'bssn'), str(ROOT)]
from bssneqs import BSSN
from constraint_damping import ConstraintDamping, build_constraint_damping
from nwave import Grid1D, ExplicitFirst642_1D, ExplicitSecond642_1D

CFL = 0.25
EPS = 1e-6


def grid(nx=801, x=20.0):
    g = Grid1D({'Nx': nx, 'Xmin': -x, 'Xmax': x, 'NGhost': 3},
               cell_centered=True)
    g.set_D1(ExplicitFirst642_1D(g.dx[0]))
    g.set_D2(ExplicitSecond642_1D(g.dx[0]))
    return g


def flat(g):
    """Flat data with alpha = 1, beta = 0 and Gt = Delta^r (C = 0)."""
    r = g.xi[0]
    u = [np.zeros_like(r) for _ in range(9)]
    u[0][:] = 1.0                   # chi
    u[1][:] = 1.0                   # g_rr
    u[2][:] = r**2                  # g_tt
    u[5][:] = -2.0 / r              # Gt
    u[6][:] = 1.0                   # alpha
    return u


def rhs_diff(g, u, **coeffs):
    """RHS with the damping on minus RHS with it off."""
    base = BSSN(g, 1.0, 2.0, True, sommerfeld_tail=False)
    damped = BSSN(g, 1.0, 2.0, True, sommerfeld_tail=False,
                  constraint_damping=ConstraintDamping(CFL, r_inner=0.0,
                                                       **coeffs))
    a = [np.zeros_like(x) for x in u]
    b = [np.zeros_like(x) for x in u]
    base.rhs(a, u, g)
    damped.rhs(b, u, g)
    return [y - x for x, y in zip(a, b)]


def bump(r, c=8.0, s=1.5):
    return np.exp(-((np.abs(r) - c) / s)**2)


class ConstraintDampingTests(unittest.TestCase):
    def setUp(self):
        self.g = grid()
        self.r = self.g.xi[0]
        self.ell = self.g.dx[0] / CFL
        # Compare away from the origin and the outer boundary stencils.
        self.ok = (np.abs(self.r) > 2.0) & (np.abs(self.r) < 16.0)

    def test_all_zero_is_bitwise_noop(self):
        g, u = self.g, flat(self.g)
        u[0][:] += EPS * bump(self.r)
        u[3][:] += EPS * bump(self.r, 6.0)
        for d in rhs_diff(g, u):
            self.assertEqual(np.abs(d).max(), 0.0)

    def test_cahd_is_four_cH_ell_times_flat_laplacian(self):
        """d_t chi += 4 c_H ell chi H, with H = 2 lap(delta chi) in flat space."""
        g, r = self.g, self.r
        u = flat(g)
        f = bump(r)
        u[0][:] += EPS * f
        s = np.abs(r)
        fp = -2 * (s - 8.0) / 1.5**2 * f
        fpp = (4 * (s - 8.0)**2 / 1.5**4 - 2 / 1.5**2) * f
        lap = fpp + 2 * fp / s
        d = rhs_diff(g, u, c_H=0.016)
        expected = 4 * 0.016 * self.ell * 2 * EPS * lap
        np.testing.assert_allclose(d[0][self.ok], expected[self.ok],
                                   atol=2e-3 * np.abs(expected).max())
        for m in range(1, 9):
            self.assertEqual(np.abs(d[m]).max(), 0.0)

    def test_camd_matches_flat_spherical_tf_derivative(self):
        """Flat: M_r = a' + 3a/r and d_t A_rr += (2/3) c_M ell (M' - M/r)."""
        g, r = self.g, self.r
        u = flat(g)
        s = np.abs(r)
        a = bump(r, 7.0, 1.2)
        u[3][:] = EPS * a
        ap = -2 * (s - 7.0) / 1.2**2 * a
        app = (4 * (s - 7.0)**2 / 1.2**4 - 2 / 1.2**2) * a
        mom = ap + 3 * a / s
        momp = app + 3 * ap / s - 3 * a / s**2
        d = rhs_diff(g, u, c_M=0.0625)
        expected = (2 / 3) * 0.0625 * self.ell * EPS * (momp - mom / s)
        np.testing.assert_allclose(d[3][self.ok], expected[self.ok],
                                   atol=2e-3 * np.abs(expected).max())
        for m in (0, 1, 2, 4, 5, 6, 7):
            self.assertEqual(np.abs(d[m]).max(), 0.0)

    def test_camd_conformal_factor_terms(self):
        """Non-uniform chi: W = sqrt(chi) prefactor and the +chi'/chi M term.

        With g_rr = 1, g_tt = r^2, K = 0:  M_r = a' + 3a/r - (3/2) a chi'/chi,
        d_t A_rr += (2/3) c_M ell sqrt(chi) (M' - M/r + (chi'/chi) M).
        """
        g, r = self.g, self.r
        u = flat(g)
        s = np.abs(r)
        q = bump(r, 8.0, 3.0)
        chi = 0.5 * (1 + 0.4 * q)
        dchi = np.sign(r) * 0.5 * 0.4 * (-2 * (s - 8.0) / 9.0) * q
        a = bump(r, 7.0, 1.2)
        ap = np.sign(r) * (-2 * (s - 7.0) / 1.2**2) * a
        u[0][:] = chi
        u[3][:] = EPS * a
        mom = ap + 3 * a / r - 1.5 * a * dchi / chi
        momp = g.D1.grad(mom)
        d = rhs_diff(g, u, c_M=0.0625)
        expected = ((2 / 3) * 0.0625 * self.ell * EPS * np.sqrt(chi)
                    * (momp - mom / r + dchi / chi * mom))
        np.testing.assert_allclose(d[3][self.ok], expected[self.ok],
                                   atol=2e-3 * np.abs(expected).max())

    def test_ccd_uses_conformal_divergence_and_feeds_the_shift(self):
        """d_t Gt -= c_G C Dbar beta, Dbar beta = b' + 2b/r; B sees it too."""
        g, r = self.g, self.r
        u = flat(g)
        s = np.abs(r)
        b = 0.1 * np.sign(r) * bump(r, 9.0, 3.0)     # odd, like beta
        c = np.sign(r) * bump(r, 8.0, 1.0)           # odd, like Gt
        u[7][:] = b
        u[5][:] += EPS * c
        bp = 0.1 * (-2 * (s - 9.0) / 9.0) * bump(r, 9.0, 3.0)
        div = bp + 2 * np.abs(b) / s
        d = rhs_diff(g, u, c_G=1.0)
        expected = -EPS * c * div
        np.testing.assert_allclose(d[5][self.ok], expected[self.ok],
                                   atol=2e-3 * np.abs(expected).max())
        # The Gamma-driver reads the finished Gt RHS: d_t B gains the same term.
        np.testing.assert_allclose(d[8][self.ok], d[5][self.ok],
                                   atol=1e-9 * np.abs(expected).max())
        # Anti-damps where the shift converges.
        grow = self.ok & (div < 0) & (np.abs(c) > 1e-3)
        self.assertTrue(grow.any())
        self.assertTrue(np.all(d[5][grow] * c[grow] > 0))

    def test_kappa_c_is_shift_independent_relaxation(self):
        g, r = self.g, self.r
        u = flat(g)
        c = np.sign(r) * bump(r, 8.0, 1.0)
        u[5][:] += EPS * c
        d = rhs_diff(g, u, kappa_C=0.1)
        np.testing.assert_allclose(d[5][self.ok], -0.1 * EPS * c[self.ok],
                                   atol=1e-3 * 0.1 * EPS)

    def test_cahd_lambda_form_adds_chi_times_connection_divergence(self):
        """cahd_form="lambda": H + chi Dhat_r C^r, Dhat_r C = C' + 2C/r.

        A pure Gt perturbation leaves the metric-form H at zero, so the CAHD
        increment is 4 c_H ell chi (C' + 2C/r) with C = eps c(r).
        """
        g, r = self.g, self.r
        u = flat(g)
        s = np.abs(r)
        c = np.sign(r) * bump(r, 8.0, 1.0)
        cp = (-2 * (s - 8.0) / 1.0) * bump(r, 8.0, 1.0)
        u[5][:] += EPS * c
        metric = rhs_diff(g, u, c_H=0.016, cahd_form="metric")[0]
        self.assertLess(np.abs(metric).max(), 1e-11)    # roundoff only
        d = rhs_diff(g, u, c_H=0.016, cahd_form="lambda")
        d_default = rhs_diff(g, u, c_H=0.016)
        np.testing.assert_array_equal(d_default[0], d[0])
        expected = metric + 4 * 0.016 * self.ell * EPS * (cp + 2 * c / r)
        np.testing.assert_allclose(d[0][self.ok], expected[self.ok],
                                   atol=2e-3 * np.abs(expected).max())

    def test_cahd_principal_form_is_chi_diffusion(self):
        g, r = self.g, self.r
        u = flat(g)
        u[0][:] = 0.8
        u[0][:] += EPS * bump(r)
        u[1][:] = 1.2
        d = rhs_diff(g, u, c_H=0.016, cahd_form="principal")
        expected = 4 * 0.016 * self.ell * u[0] * 2 * g.D2.grad(u[0]) / 1.2
        np.testing.assert_allclose(d[0][3:-3], expected[3:-3], rtol=1e-12,
                                   atol=1e-20)
        with self.assertRaises(ValueError):
            ConstraintDamping(CFL, c_H=1.0, cahd_form="ricci")

    def test_camd_d2_form_uses_direct_second_derivative_stencils(self):
        """camd_form="d2": at the Nyquist mode D1(D1 u) = 0 while D2 u =
        -(272/45) u / h^2, so d2 minus d1d1 isolates the principal stencils:
        (2/3) c_M ell W [D2 A_rr / g_rr - (2/3) D2 K]."""
        g, r, h = self.g, self.r, self.g.dx[0]
        nyq = np.where(np.arange(r.size) % 2 == 0, 1.0, -1.0)
        for field, coef in ((3, 1.0 / 1.2), (4, -2.0 / 3.0)):
            u = flat(g)
            u[1][:] = 1.2                           # g_rr != 1 pins the 1/g_rr
            u[field][:] = EPS * nyq
            a = rhs_diff(g, u, c_M=0.0625)[3]
            b = rhs_diff(g, u, c_M=0.0625, camd_form="d2")[3]
            expected = ((2 / 3) * 0.0625 * self.ell * coef
                        * (-(272 / 45) / h**2) * EPS * nyq)
            np.testing.assert_allclose((b - a)[self.ok], expected[self.ok],
                                       rtol=1e-9, atol=1e-12 * np.abs(expected).max())

    def test_camd_d2_form_matches_d1d1_on_smooth_data(self):
        g, r = self.g, self.r
        u = flat(g)
        u[3][:] = EPS * bump(r, 7.0, 1.2)
        u[4][:] = EPS * bump(r, 9.0, 1.5)
        a = rhs_diff(g, u, c_M=0.0625)[3]
        b = rhs_diff(g, u, c_M=0.0625, camd_form="d2")[3]
        np.testing.assert_allclose(b[self.ok], a[self.ok],
                                   atol=1e-4 * np.abs(a).max())
        with self.assertRaises(ValueError):
            ConstraintDamping(CFL, c_M=1.0, camd_form="d3")

    def test_window_switches_terms_off_at_the_puncture(self):
        cd = ConstraintDamping(CFL, c_H=1.0, r_inner=0.5)
        w = cd.window(np.array([0.025, 0.25, 0.5, 1.0, 2.0]))
        self.assertLess(w[0], 1e-9)
        self.assertLess(w[1], 4e-3)
        self.assertGreater(w[3], 0.999)
        np.testing.assert_array_equal(
            ConstraintDamping(CFL, c_H=1.0, r_inner=0.0).window(np.ones(3)),
            np.ones(3))

    def test_ell_is_h_over_cfl(self):
        """Halving the CFL doubles every term (ell = h / CFL)."""
        g, u = self.g, flat(self.g)
        u[0][:] += EPS * bump(self.r)
        a = rhs_diff(g, u, c_H=0.016)[0]
        base = BSSN(g, 1.0, 2.0, True, sommerfeld_tail=False)
        damped = BSSN(g, 1.0, 2.0, True, sommerfeld_tail=False,
                      constraint_damping=ConstraintDamping(
                          CFL / 2, c_H=0.016, r_inner=0.0))
        x = [np.zeros_like(v) for v in u]
        y = [np.zeros_like(v) for v in u]
        base.rhs(x, u, g)
        damped.rhs(y, u, g)
        np.testing.assert_allclose(y[0] - x[0], 2 * a, rtol=1e-9, atol=1e-20)

    def test_parameter_table(self):
        self.assertIsNone(build_constraint_damping({'cfl': 0.25}))
        self.assertIsNone(build_constraint_damping(
            {'cfl': 0.25, 'constraint_damping': {'c_H': 0.0}}))
        cd = build_constraint_damping(
            {'cfl': 0.25, 'constraint_damping': {'c_H': 0.016, 'c_M': 0.0625,
                                                 'c_G': 1.0}})
        self.assertEqual((cd.c_H, cd.c_M, cd.c_G, cd.r_inner, cd.cahd_form),
                         (0.016, 0.0625, 1.0, 0.5, "lambda"))
        self.assertEqual(ConstraintDamping(CFL).cahd_form, "lambda")
        for bad in ({'c_h': 1.0}, {'r_inner': -1.0}, {'c_H': float('nan')}):
            with self.assertRaises(ValueError):
                build_constraint_damping({'cfl': 0.25,
                                          'constraint_damping': bad})
        with self.assertRaises(ValueError):
            BSSN(self.g, 1.0, 2.0, True, constraint_damping={'c_H': 1.0})


if __name__ == '__main__':
    unittest.main()
