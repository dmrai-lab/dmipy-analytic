"""The JAX diffusion kurtosis forms against their NumPy definitions."""

import numpy as np
import pytest

from dmipy_analytic import kurtosis

jax = pytest.importorskip("jax")

from dmipy_analytic.jax import kurtosis as jkurtosis

from .rounding import U64, x64


def test_directional_jit_and_derivative_at_zero_kurtosis():
    b, diffusivity = 1.2e9, 0.9e-9
    with x64():
        signal = jax.jit(jkurtosis.directional)(b, diffusivity, 0.7)
        derivative = jax.grad(jkurtosis.directional, argnums=2)(b, diffusivity, 0.0)
    np.testing.assert_allclose(signal, kurtosis.directional(b, diffusivity, 0.7), rtol=16 * U64, atol=0)
    expected_derivative = np.exp(-b * diffusivity) * (b * diffusivity) ** 2 / 6.0
    np.testing.assert_allclose(derivative, expected_derivative, rtol=16 * U64, atol=0)


@pytest.mark.parametrize(
    ("diffusivity", "excess_kurtosis"),
    [(1e-9, -1.5), ([1e-9, 0.9e-9], [-1.5, 0.7])],
    ids=["scalar-parameters", "list-parameters"],
)
def test_directional_matches_numpy_with_python_lists(diffusivity, excess_kurtosis):
    b = [0.0, 1e9]
    with x64():
        signal = jkurtosis.directional(b, diffusivity, excess_kurtosis)
    expected = kurtosis.directional(b, diffusivity, excess_kurtosis)
    np.testing.assert_allclose(signal, expected, rtol=16 * U64, atol=0)


def test_tensor_jit_matches_numpy():
    b = np.array([0.0, 3e8, 8e8, 1.1e9])
    direction = np.array([[0, 0, 0], [1, 0, 0], [0.6, -0.8, 0], [0, 0, 1]])
    diffusion_tensor = 1e-9 * np.array([[1.7, 0.2, 0.0], [0.2, 0.9, 0.1], [0.0, 0.1, 0.6]])
    axis = np.array([0.6, 0.8, 0.0])
    kurtosis_tensor = 2 * np.einsum("i,j,k,l->ijkl", axis, axis, axis, axis)
    with x64():
        signal = jax.jit(jkurtosis.tensor)(b, direction, diffusion_tensor, kurtosis_tensor)
    # Allow for differences in the order of the four contractions and rounding of the exponential.
    expected = kurtosis.tensor(b, direction, diffusion_tensor, kurtosis_tensor)
    np.testing.assert_allclose(signal, expected, rtol=64 * U64, atol=0)


def test_tensor_matches_numpy_with_python_lists():
    b = [0.0, 1e9]
    direction = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    diffusion_tensor = [[1.7e-9, 0.2e-9, 0.0], [0.2e-9, 0.9e-9, 0.0], [0.0, 0.0, 0.6e-9]]
    kurtosis_tensor = np.zeros((3, 3, 3, 3))
    kurtosis_tensor[0, 0, 0, 0] = 2.0
    kurtosis_components = kurtosis_tensor.tolist()
    with x64():
        signal = jkurtosis.tensor(b, direction, diffusion_tensor, kurtosis_components)
    expected = kurtosis.tensor(b, direction, diffusion_tensor, kurtosis_components)
    np.testing.assert_allclose(signal, expected, rtol=64 * U64, atol=0)
