"""Optional constraint damping for the 1D spherical BSSN right-hand side.

Three independently switchable terms, written as in the BSSN damping paper
(Black et al., in prep.), with ell = h / CFL (a single number on this uniform,
globally stepped grid):

    CAHD  d_t phi    -= c_H ell H            i.e.  d_t chi += 4 c_H ell chi H
    CAMD  d_t Abar_ij += c_M ell W [D_(i M_j)]^TF,  W = sqrt(chi)
    CCD   d_t Gt^r   -= c_G C^r Dbar_j beta^j  (and optionally -kappa_C C^r)

H, M_r and C^r are the code's own constraints (bssneqs.get_constraints): H is
normalized so that H = 2 lap(delta chi) in flat space, M_r is the covariant
momentum constraint and C^r = Gt^r - Delta^r.  In spherical symmetry the rr
component of the trace-free symmetrized derivative is

    [D_(r M_r)]^TF = (2/3) [M_r' - (grr'/grr + gtt'/gtt) M_r / 2 + (chi'/chi) M_r],

and only Abar_rr is evolved (Abar_thth follows from tracelessness), so CAMD
acts on Abar_rr alone.  The CCD term is added to the finished Gt^r RHS before
the Gamma-driver reads it, so it feeds the shift.

CAHD defaults to cahd_form = "lambda" (H + chi Dhat_r C^r), which matches
NRPy/DRPy's connection-form Hamiltonian constraint.  The metric-only form
("metric") is linearly unstable at mid-wavenumbers even for small c_H and is
retained only as an opt-in diagnostic variant.

All three terms are multiplied by w(r) = 1 - exp(-(|r|/r_inner)^8), which
switches them off at the puncture, where chi ~ r^4 makes M_r and the
chi'/chi factor stiff.  r_inner = 0 disables the window.
"""
import numpy as np


class ConstraintDamping:
    """Switchable CAHD / CAMD / CCD.  All coefficients zero is a no-op."""

    CAHD_FORMS = ("metric", "lambda", "lambda2", "principal")
    # How M_r' is discretized: "d1d1" applies D1 to the computed M_r; "d2"
    # replaces the principal A_rr'' and K'' parts with direct second-derivative
    # stencils, as NRPy does when it expands D_(i M_j) symbolically.
    CAMD_FORMS = ("d1d1", "d2")

    def __init__(self, cfl, c_H=0.0, c_M=0.0, c_G=0.0, kappa_C=0.0,
                 r_inner=0.5, cahd_form="lambda", camd_form="d1d1"):
        if cahd_form not in self.CAHD_FORMS:
            raise ValueError(f"constraint damping: cahd_form must be one of "
                             f"{self.CAHD_FORMS}")
        if camd_form not in self.CAMD_FORMS:
            raise ValueError(f"constraint damping: camd_form must be one of "
                             f"{self.CAMD_FORMS}")
        self.cahd_form, self.camd_form = cahd_form, camd_form
        for name, v in (("cfl", cfl), ("r_inner", r_inner)):
            if not np.isfinite(v) or v < 0.0 or (name == "cfl" and v == 0.0):
                raise ValueError(f"constraint damping: invalid {name} = {v}")
        for name, v in (("c_H", c_H), ("c_M", c_M), ("c_G", c_G),
                        ("kappa_C", kappa_C)):
            if not np.isfinite(v):
                raise ValueError(f"constraint damping: {name} must be finite")
        self.cfl = float(cfl)
        self.c_H, self.c_M = float(c_H), float(c_M)
        self.c_G, self.kappa_C = float(c_G), float(kappa_C)
        self.r_inner = float(r_inner)
        self._w = None

    @property
    def active(self):
        return any((self.c_H, self.c_M, self.c_G, self.kappa_C))

    def window(self, r):
        if self._w is None or len(self._w) != len(r):
            self._w = (np.ones_like(r) if self.r_inner == 0.0
                       else 1.0 - np.exp(-(np.abs(r) / self.r_inner)**8))
        return self._w

    def apply(self, chi_rhs, A_rr_rhs, Gamma_r_rhs, ham, mom, gamcon, d_mom,
              chi, g_rr, g_tt, beta_r, d_beta_r, d_chi, d_g_rr, d_g_tt, r, h,
              d_gamcon=None, d2_chi=None):
        """Add the active terms in place.  d_mom = M_r' (see camd_form), unused if c_M = 0."""
        w = self.window(r)
        ell = h / self.cfl
        if self.c_H:
            if self.cahd_form in ("lambda", "lambda2"):
                # H as NRPy/DRPy build it: the conformal Ricci uses the
                # evolved connection in gammabar_k(i Dhat_j) Lambdabar^k, so
                # its trace exceeds the metric-only one by Dhat_k C^k, and
                # H_Lambda = H + chi (C' + 2 C / r) exactly.  "lambda2"
                # doubles the correction (a diagnostic variant).
                f = 1.0 if self.cahd_form == "lambda" else 2.0
                hd = ham + f * chi * (d_gamcon + 2.0 * gamcon / r)
            elif self.cahd_form == "principal":
                hd = 2.0 * d2_chi / g_rr
            else:
                hd = ham
            chi_rhs += 4.0 * self.c_H * ell * w * chi * hd
        if self.c_M:
            tf = (2.0 / 3.0) * (
                d_mom - 0.5 * (d_g_rr / g_rr + d_g_tt / g_tt) * mom
                + (d_chi / chi) * mom)
            A_rr_rhs += self.c_M * ell * w * np.sqrt(np.abs(chi)) * tf
        if self.c_G or self.kappa_C:
            div_beta = d_beta_r + beta_r * (0.5 * d_g_rr / g_rr + d_g_tt / g_tt)
            Gamma_r_rhs -= w * (self.c_G * div_beta + self.kappa_C) * gamcon


def build_constraint_damping(params):
    """Build from the optional [constraint_damping] table; None if absent/off."""
    tab = params.get("constraint_damping")
    if tab is None:
        return None
    known = {"c_H", "c_M", "c_G", "kappa_C", "r_inner", "cahd_form",
             "camd_form"}
    bad = set(tab) - known
    if bad:
        raise ValueError(f"[constraint_damping]: unknown keys {sorted(bad)}")
    cd = ConstraintDamping(params["cfl"], **tab)
    return cd if cd.active else None
