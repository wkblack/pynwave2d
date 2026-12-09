"""End-to-end checks of BSSN derivative selector metadata."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bssn")]
from bssnutils import init_derivative_operators
from nwave.explicitderivs import ExplicitSecond642_1D
from nwave.types import DerivType


class BSSNDerivativeSelectionTests(unittest.TestCase):
    def test_e642_second_derivative_reports_second_derivative_tag(self):
        r = np.linspace(1.0, 2.0, 33)
        _, d2 = init_derivative_operators(r, {"D1": "E642", "D2": "E642"})
        self.assertIsInstance(d2, ExplicitSecond642_1D)
        np.testing.assert_allclose(d2.grad(r**2), 2.0, rtol=0.0, atol=1e-10)
        self.assertIs(d2.get_type(), DerivType.D2_E642)
