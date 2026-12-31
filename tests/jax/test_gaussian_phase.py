"""The weights of a step in the Gaussian-phase sums: the JAX twin against ``dmipy_analytic._gaussian_phase.step_weights``, and its
slope where a branch not taken could spoil it, at no decay in a step and at very many."""
import pytest

pytest.importorskip("jax")

import jax
import numpy as np

from dmipy_analytic._gaussian_phase import step_weights
from dmipy_analytic.jax import _gaussian_phase as twin

from .rounding import x64


def test_the_weights_and_their_slopes_from_no_decay_to_very_many():
    with x64():
        for z in (0.0, 1e-9, 0.5, 1.0 - 1e-12, 1.0, 7.0, 1e4):
            np.testing.assert_allclose([float(w) for w in twin.step_weights(z)], step_weights(z)[:2], rtol=1e-15)
        slope = jax.jacfwd(lambda z: jax.numpy.stack(twin.step_weights(z)))
        np.testing.assert_allclose(slope(0.0), [-1 / 2, -1 / 6], rtol=1e-15)
        np.testing.assert_allclose(slope(1e30), [0.0, 0.0], atol=1e-50)
        back = jax.jacrev(lambda z: jax.numpy.stack(twin.step_weights(z)))
        np.testing.assert_allclose(back(0.0), [-1 / 2, -1 / 6], rtol=1e-15)
        np.testing.assert_allclose(back(1e30), [0.0, 0.0], atol=1e-50)
