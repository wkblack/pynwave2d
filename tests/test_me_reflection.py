"""Regression: first derivatives are odd under spatial reflection."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nwave.cd import NCompactDerivative
from nwave.types import CFDSolve, DerivType


class MEReflectionTests(unittest.TestCase):
    def test_d1_reflection_and_affine_fields(self):
        for n in (33, 65):
            x = np.linspace(-1.0, 1.0, n)
            f = np.exp(0.3*x) + np.sin(4*x+0.2)
            for kind in (DerivType.D1_ME44, DerivType.D1_ME642):
                for method in (CFDSolve.D_LU, CFDSolve.D_INV):
                    with self.subTest(n=n, kind=kind, method=method):
                        d = NCompactDerivative.deriv(x, kind, method)
                        np.testing.assert_allclose(d.grad(np.ones(n)), 0., atol=1e-11)
                        np.testing.assert_allclose(d.grad(x), 1., atol=1e-11, rtol=0.)
                        np.testing.assert_allclose(d.grad(f[::-1]), -d.grad(f)[::-1],
                                                   atol=1e-11, rtol=0.)
