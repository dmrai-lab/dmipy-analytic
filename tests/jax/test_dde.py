"""The JAX twins of the Gaussian forms of ``dmipy_analytic.dde`` against their float64 numpy definitions, in float32.

``dde_btensor``: ``b (n1 n1^T + n2 n2^T)`` with ``b`` formed in float64 and rounded once, ``n1`` and ``k`` rounded
(2 x 3 inputs), a normalisation, a cross product and a rotation (``cos``, ``sin`` of a rounded ``psi``: about 20
operations in all): ``(1 + 6 + 20) U32`` relative per entry, scaled by the entry's own size, so absolutely
``27 U32 b``. ``gaussian_dde``: ``exp(-x)`` for ``x`` a sum of nine products of rounded inputs
(:func:`rounding.exp_rtol`, ``2 + 9 + 27`` counted, ``|x| <= x_max``)."""
import numpy as np
import numpy.testing as npt
import pytest

pytest.importorskip("jax")

from dmipy_analytic import dde
from dmipy_analytic.jax import dde as jdde
from .rounding import U32, exp_rtol

N1 = np.array([0.0, 0.6, 0.8])
K = np.array([1.0, 0.0, 0.0])
PSI = np.linspace(0.0, np.pi, 9)
DT = np.array([[1.7, 0.3, 0.1], [0.3, 0.6, -0.2], [0.1, -0.2, 0.4]]) * 1e-9


def test_btensor_twin_matches_numpy_in_float32():
    b = dde.dde_b_value(0.04, 3e-3, 20e-3)
    ref = dde.dde_btensor(PSI, 0.04, 3e-3, 20e-3, N1, K)
    got = np.asarray(jdde.dde_btensor(PSI.astype(np.float32), 0.04, 3e-3, 20e-3, N1.astype(np.float32),
                                      K.astype(np.float32)))
    npt.assert_allclose(got, ref, rtol=0, atol=27 * U32 * b * 2)


def test_gaussian_twin_matches_numpy_in_float32():
    ref = dde.gaussian_dde(PSI, 0.04, 3e-3, 20e-3, DT, N1, K)
    x_max = -np.log(ref.min())
    got = np.asarray(jdde.gaussian_dde(PSI.astype(np.float32), 0.04, 3e-3, 20e-3, (DT * 1e9).astype(np.float32) * 1e-9,
                                       N1.astype(np.float32), K.astype(np.float32)))
    npt.assert_allclose(got, ref, rtol=exp_rtol(x_max, 2, 9 + 27))
