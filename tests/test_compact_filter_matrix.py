"""Compact filters must give the same result across fields and RK stages."""
import numpy as np
import unittest
from nwave.cf import NCompactFilter, CompactFilterTypes
from nwave.types import CFDSolve, FilterApply

def test_reusing_compact_filter_preserves_matrix_and_output(name):
    kind = next(kind for kind in CompactFilterTypes if kind.name == name)
    x = np.linspace(0, 1, 65)
    def make(backend):
        return NCompactFilter.init_filter(x, kind, FilterApply.RHS, backend, 1, False, .25)
    f = make(CFDSolve.LUSOLVE)
    reference = make(CFDSolve.SCIPY)
    a = np.sin(6*np.pi*x)
    b = np.cos(34*np.pi*x)
    original = f.P.copy()
    expected = reference.filter(a)
    np.testing.assert_allclose(f.filter(a), expected, atol=1e-12, rtol=0)
    f.filter(b)
    np.testing.assert_array_equal(f.P, original)
    np.testing.assert_allclose(f.filter(a), expected, atol=1e-12, rtol=0)


class CompactFilterMatrixTest(unittest.TestCase):
    def test_F2(self):
        test_reusing_compact_filter_preserves_matrix_and_output("F2")

    def test_JTT4(self):
        test_reusing_compact_filter_preserves_matrix_and_output("JTT4")

    def test_JTT6(self):
        test_reusing_compact_filter_preserves_matrix_and_output("JTT6")

    def test_JTT8(self):
        test_reusing_compact_filter_preserves_matrix_and_output("JTT8")

    def test_JTP6(self):
        test_reusing_compact_filter_preserves_matrix_and_output("JTP6")

    def test_JTP8(self):
        test_reusing_compact_filter_preserves_matrix_and_output("JTP8")


if __name__ == "__main__":
    unittest.main()
