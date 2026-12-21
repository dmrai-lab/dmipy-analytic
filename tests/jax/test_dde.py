"""The JAX twins of the Gaussian forms of ``dmipy_analytic.dde`` against their float64 numpy definitions, in float32.

``dde_btensor``: ``b (n1 n1^T + n2 n2^T)`` with ``b`` formed in float64 and rounded once, ``n1`` and ``k`` rounded
(2 x 3 inputs), a normalisation, a cross product and a rotation (``cos``, ``sin`` of a rounded ``psi``: about 20
operations in all): ``(1 + 6 + 20) U32`` relative per entry, scaled by the entry's own size, so absolutely
``27 U32 b``. ``gaussian_dde``: ``exp(-x)`` for ``x`` a sum of nine products of rounded inputs
(:func:`rounding.exp_rtol`, ``2 + 9 + 27`` counted, ``|x| <= x_max``)."""
import numpy as np
import numpy.testing as npt
import pytest

jax = pytest.importorskip("jax")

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


# ---- the transforms the package advertises: dynamic directions, vmap over directions, grad in g (float64, vs numpy)
@pytest.fixture(scope="module")
def x64():
    with jax.enable_x64(True):
        yield


def test_jit_with_dynamic_directions_matches_numpy(x64):
    f = jax.jit(jdde.gaussian_dde, static_argnums=(2, 3))     # durations are static (checked on concrete values)
    got = np.asarray(f(PSI, 0.04, 3e-3, 20e-3, DT, N1, K))
    npt.assert_allclose(got, dde.gaussian_dde(PSI, 0.04, 3e-3, 20e-3, DT, N1, K), rtol=1e-12)


def test_vmap_over_directions_matches_numpy(x64):
    n1s = np.array([N1, [0.0, 0.8, -0.6], [0.0, 1.0, 0.0]])
    f = jax.vmap(lambda n1: jdde.gaussian_dde(PSI, 0.04, 3e-3, 20e-3, DT, n1, K))
    got = np.asarray(f(n1s))
    ref = np.stack([dde.gaussian_dde(PSI, 0.04, 3e-3, 20e-3, DT, n, K) for n in n1s])
    npt.assert_allclose(got, ref, rtol=1e-12)


def test_grad_in_g_matches_numpy_central_difference(x64):
    g, h = 0.04, 1e-6
    got = jax.grad(lambda gg: jdde.gaussian_dde(0.7, gg, 3e-3, 20e-3, DT, N1, K).sum())(g)
    num = (dde.gaussian_dde(0.7, g + h, 3e-3, 20e-3, DT, N1, K).sum()
           - dde.gaussian_dde(0.7, g - h, 3e-3, 20e-3, DT, N1, K).sum()) / (2 * h)
    npt.assert_allclose(float(got), num, rtol=1e-7)


def test_eager_refusals_remain_and_durations_are_refused():
    with pytest.raises(ValueError, match="perpendicular to n1"):
        jdde.dde_btensor(0.1, 0.1, 3e-3, 20e-3, [0, 0, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="3-vectors"):
        jax.jit(jdde.dde_btensor, static_argnums=(2, 3))(0.1, 0.1, 3e-3, 20e-3, np.zeros(2), K)
    with pytest.raises(ValueError, match="negative"):
        jdde.gaussian_dde(0.1, 0.05, -3e-3, -2e-3, DT, N1, K)
