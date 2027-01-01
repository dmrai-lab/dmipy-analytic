"""The JAX twins of ``dmipy_analytic.restricted.matrix_method`` against the numpy forms.

The twin is a Strang split (half a step of diffusion, a step of precession, half a step of diffusion) of the mode
coefficients; the numpy form is the exact product of matrix exponentials over the runs of a piecewise-constant
waveform. The twin differs from the exact signal by the splitting error and by rounding, each derived:

* the Strang split has the local error ``dt^3 / 12`` times the norm of the double commutator of the diffusion and the
  precession generators, ``|[A, [A, B]]| ~ (D lam_max)^2 gamma g beta_max`` for the largest eigenvalue ``lam_max`` and
  position eigenvalue ``beta_max`` kept, and the global error is ``n_t`` times it; the test evaluates it for the
  waveform and the pore in question and requires the twin within it, plus rounding;
* the rounding of the scan is ``n_t (2 N + 4) U64`` in float64 (a complex matrix-vector product with ``N`` modes twice
  per step and four elementwise operations), absolute on the unit scale of the state.
"""
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy.linalg")

import jax.numpy as jnp

from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted import matrix_method as mm
from dmipy_analytic.jax.restricted import matrix_method as jmm
from .rounding import U64, x64

D = 2e-9


def _waveform(G, delta, Delta, steps):
    dt = delta / steps
    nd, nD = steps, int(round(Delta / dt))
    g = np.zeros(nD + nd)
    g[:nd] = G
    g[nD:nD + nd] = -G
    return g, dt


def _splitting_bound(pore, g, dt):
    lam_max = float(np.max(pore.lam))
    beta_max = float(np.max(np.abs(np.linalg.eigvalsh(pore.B))))
    return len(g) * dt ** 3 / 12.0 * (D * lam_max) ** 2 * GAMMA * float(np.max(np.abs(g))) * beta_max


@pytest.mark.parametrize("shape, size, n_modes", [("plane", 4e-6, 8), ("cylinder", 4e-6, (3, 5)),
                                                  ("sphere", 6e-6, (3, 5))])
def test_the_strang_split_is_the_exact_signal_within_its_splitting_error(shape, size, n_modes):
    g, dt = _waveform(0.05, 0.004, 0.01, 40)
    pore = mm.MatrixPore(shape, size, D, n_modes=n_modes)
    exact = abs(pore.signal(g, dt))
    with x64():
        twin = float(jmm.matrix_restricted_signal(shape, jnp.asarray(g), dt, D, size, n_modes=n_modes))
    bound = _splitting_bound(pore, g, dt) + len(g) * (2 * len(pore.lam) + 4) * U64
    assert abs(twin - exact) <= bound


def test_the_batch_is_the_signal_of_each_schedule_and_matches_the_numpy_batch():
    g, dt = _waveform(0.05, 0.004, 0.01, 40)
    gs = np.stack([g, 0.5 * g, np.zeros_like(g)])
    n_modes = (3, 5)
    with x64():
        batch = np.asarray(jmm.matrix_restricted_batch("cylinder", jnp.asarray(gs), dt, D, 4e-6, n_modes=n_modes))
        singles = np.array([float(jmm.matrix_restricted_signal("cylinder", jnp.asarray(x), dt, D, 4e-6,
                                                               n_modes=n_modes)) for x in gs])
    pore = mm.MatrixPore("cylinder", 4e-6, D, n_modes=n_modes)
    rounding = len(g) * (2 * len(pore.lam) + 4) * U64                  # the batch fuses the products differently
    assert np.all(np.abs(batch - singles) <= rounding)
    exact = mm.matrix_restricted_batch("cylinder", gs, dt, D, 4e-6, n_modes=n_modes)
    assert np.all(np.abs(batch - exact) <= _splitting_bound(pore, g, dt) + len(g) * (2 * len(pore.lam) + 4) * U64)
    assert batch[2] == pytest.approx(1.0, abs=1e-12)


def test_the_signal_is_differentiable_in_the_diffusivity():
    import jax
    g, dt = _waveform(0.05, 0.004, 0.01, 40)
    with x64():
        slope = float(jax.grad(lambda d: jmm.matrix_restricted_signal(
            "plane", jnp.asarray(g), dt, d, 4e-6, n_modes=8))(D))
        step = 1e-12
        modes = jmm._pore_modes("plane", 4e-6, 8)                      # a traced waveform is split at its own steps
        finite = float((jmm.strang_signal(jnp.asarray(g), dt, D + step, *modes)
                        - jmm.strang_signal(jnp.asarray(g), dt, D - step, *modes)) / (2 * step))
    assert slope == pytest.approx(finite, rel=1e-5)


def test_concrete_defaults_report_the_measured_strang_truncation():
    g = jnp.asarray(np.repeat([0.3, 0.0, -0.3], [4, 8, 4]))
    args = (0.5e-3, 2e-9, 20e-6)
    result, info = jmm.matrix_restricted_signal("cylinder", g, *args, return_info=True)
    parts = jmm.settled_parts("cylinder", g, *args, n_modes=info.n_modes)
    larger = jmm.strang_signal(jnp.repeat(g, parts), args[0] / parts, args[1],
                               *jmm._pore_modes("cylinder", args[2], info.comparison_modes))
    assert info.truncation_error == float(abs(result - larger))
    assert info.truncation_error <= 1e-4
    batch, measured = jmm.matrix_restricted_batch("cylinder", jnp.stack([g, g / 2]), *args, return_info=True)
    assert float(batch[0]) == float(result)
    assert measured[0] == info


def test_traced_waveform_requires_a_static_pair():
    import jax

    g = jnp.ones(8)
    with pytest.raises(ValueError, match="n_modes.*explicit"):
        jax.jit(lambda wave: jmm.matrix_restricted_signal("sphere", wave, 1e-4, D, 20e-6))(g)
    assert jax.jit(lambda wave: jmm.matrix_restricted_signal("sphere", wave, 1e-4, D, 20e-6,
                                                             n_modes=(4, 3)))(g) > 0


@pytest.mark.parametrize("shape, size, n_modes", [("plane", 1e-6, 12), ("cylinder", 1e-6, (4, 4)), ("sphere", 1e-6, (4, 4))])
def test_a_concrete_waveform_is_split_until_the_loss_of_a_small_pore_stands_still(shape, size, n_modes):
    dt = 25e-6
    g = 0.28 * np.sin(np.linspace(0.0, 4 * np.pi, 400))
    exact = 1 - abs(mm.MatrixPore(shape, size, D, n_modes=n_modes).signal(g, dt))
    with x64():
        once = 1 - float(jmm.strang_signal(jnp.asarray(g), dt, D, *jmm._pore_modes(shape, size, n_modes)))
        twin = 1 - float(jmm.matrix_restricted_signal(shape, jnp.asarray(g), dt, D, size, n_modes=n_modes))
        assert abs(once / exact - 1) > 0.015, "the case must show the fault"
        assert abs(twin / exact - 1) < 1e-3
        with pytest.raises(ValueError, match="^split_not_converged: .*takes the steps exactly"):
            jmm.matrix_restricted_signal(shape, jnp.asarray(g), 40 * dt, D, size / 5, n_modes=n_modes)


SMALL = 0.1 * np.concatenate([np.ones(17), np.zeros(23), -np.ones(17)])          # 0.1 ms steps, two pulses


def test_a_concrete_batch_for_plates_settles_the_parts_of_each_schedule():
    """The batch went through ``vmap``, where nothing is concrete, and lost four times too much between plates of 0.5 um."""
    gs = np.stack([SMALL, 0.3 * SMALL])
    with x64():
        got = 1.0 - np.asarray(jmm.matrix_restricted_batch("plane", jnp.asarray(gs), 1e-4, D, 0.5e-6))
    want = 1.0 - np.asarray(mm.matrix_restricted_batch("plane", gs, 1e-4, D, 0.5e-6))
    np.testing.assert_allclose(got, want, rtol=2e-3)


def test_a_traced_waveform_says_that_its_steps_are_not_measured_unless_the_parts_are_stated():
    def loss(**kw):
        return 1.0 - float(jax.jit(lambda g: jmm.matrix_restricted_signal("plane", g, 1e-4, D, 0.5e-6, **kw))(SMALL))

    want = 1.0 - float(mm.matrix_restricted_signal("plane", SMALL, 1e-4, D, 0.5e-6))
    with x64():
        with pytest.warns(UserWarning, match="^split_not_measured: .*settled_parts"):
            assert loss() > 3.9 * want
        parts = jmm.settled_parts("plane", SMALL, 1e-4, D, 0.5e-6, n_modes=None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert loss(parts=parts) == pytest.approx(want, rel=2e-3)
            batch = jax.jit(lambda g: jmm.matrix_restricted_batch("plane", g, 1e-4, D, 0.5e-6, parts=parts))(SMALL[None])
            assert 1.0 - float(batch[0]) == pytest.approx(want, rel=2e-3)
            jmm.matrix_restricted_signal("plane", SMALL, 1e-4, D, 0.5e-6)              # a concrete one has nothing to say


@pytest.mark.parametrize("shape,n_modes", [("plane", None), ("cylinder", (8, 6))])
def test_stated_parts_are_held_to_the_settled_number_for_a_concrete_waveform(shape, n_modes):
    args = (shape, SMALL, 1e-4, D, 0.5e-6)
    with x64():
        settled = jmm.settled_parts(*args, n_modes=n_modes)
        with pytest.raises(ValueError, match=rf"^split_not_converged: parts={settled // 2} .* stands still at {settled}$"):
            jmm.matrix_restricted_signal(*args, n_modes=n_modes, parts=settled // 2)
        same, finer = (float(jmm.matrix_restricted_signal(*args, n_modes=n_modes, parts=k)) for k in (settled, 2 * settled))
        assert same == float(jmm.matrix_restricted_signal(*args, n_modes=n_modes)) != finer
        assert finer == pytest.approx(same, abs=1e-3 * (1.0 - same))
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="^parts is a positive integer"):
            jmm.matrix_restricted_signal(*args, n_modes=n_modes, parts=bad)


@pytest.mark.parametrize("size", [3e-6, 1e-5, 1.8e-5])
def test_a_schedule_without_a_gradient_is_one_and_is_not_refused(size):
    """Every scan has one. Nothing is lost there, and the rounding of some thousand steps (1e-10) is no loss that fails to settle."""
    pair = np.r_[np.ones(300), np.zeros(600), -np.ones(300)]
    gs = np.stack([0 * pair, 1e-7 * pair, 1e-3 * pair, 0.1 * pair])                # rounding, some 1e-10; then losses far above it
    with x64():
        got = np.asarray(jmm.matrix_restricted_batch("plane", jnp.asarray(gs), 4e-5, D, size))
    want = mm.matrix_restricted_batch("plane", gs, 4e-5, D, size)
    np.testing.assert_allclose(got[:2], 1.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(1 - got[2:], 1 - want[2:], rtol=2e-3)
