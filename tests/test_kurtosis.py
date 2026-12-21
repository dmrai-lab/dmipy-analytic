"""DKI against the exact signals of Gaussian compartments."""

import numpy as np
import pytest

from dmipy_analytic import gaussian, kurtosis


def _mixture_log_signal(b, first, second, fraction):
    """Log of the weighted sum of exponentials, stable near b = 0."""
    return -b * first + np.log1p(fraction * np.expm1(-b * (second - first)))


def _assert_third_order_error(log_signal, log_mixture):
    error = np.abs(log_signal - log_mixture)
    # Halving b reduces the leading O(b^3) error by eight.
    np.testing.assert_allclose(error[:-1] / error[1:], 8.0, rtol=0.01)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_kurtosis_is_exactly_gaussian(dtype):
    b = np.array([0.0, 1.5e8, 8e8, 1.7e9], dtype=dtype)
    diffusivity = dtype(1.1e-9)
    np.testing.assert_array_equal(kurtosis.directional(b, diffusivity, np.float64(0)), gaussian.ball(b, diffusivity))

    direction = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0.6, -0.8, 0]], dtype=dtype)
    diffusion_tensor = 1e-9 * np.array([[1.7, 0.2, 0.0], [0.2, 0.9, 0.1], [0.0, 0.1, 0.6]], dtype=dtype)
    signal = kurtosis.tensor(b, direction, diffusion_tensor, np.zeros((3, 3, 3, 3)))
    np.testing.assert_array_equal(signal, gaussian.tensor(b, direction, diffusion_tensor))


def test_directional_matches_two_gaussian_mixture_through_second_order():
    first, second, fraction = 0.5e-9, 2.0e-9, 0.35
    mean = (1 - fraction) * first + fraction * second
    variance = fraction * (1 - fraction) * (second - first) ** 2
    apparent_kurtosis = 3 * variance / mean ** 2
    b = np.array([2e7, 1e7, 5e6, 2.5e6])

    log_signal = np.log(kurtosis.directional(b, mean, apparent_kurtosis))
    np.testing.assert_allclose(6 * (log_signal + b * mean) / (b * mean) ** 2, apparent_kurtosis, rtol=1e-10)
    _assert_third_order_error(log_signal, _mixture_log_signal(b, first, second, fraction))


def test_tensor_matches_two_anisotropic_gaussians_through_second_order():
    # A rank-one tensor contrast gives a fully symmetric W with mixed Cartesian entries.
    axis = np.array([0.6, 0.8, 0.0])
    first = np.diag([0.8e-9, 0.5e-9, 1.7e-9])
    contrast, fraction = 1.6e-9, 0.3
    second = first + contrast * np.outer(axis, axis)
    mean = (1 - fraction) * first + fraction * second
    mean_diffusivity = np.mean(np.diag(mean))
    kurtosis_scale = 3 * fraction * (1 - fraction) * (contrast / mean_diffusivity) ** 2
    kurtosis_tensor = kurtosis_scale * np.einsum("i,j,k,l->ijkl", axis, axis, axis, axis)
    directions = np.array([[1, 0, 0], [0.8, 0.6, 0], [-0.8, 0.6, 0], [0, 0, 1]])
    b = np.array([2e7, 1e7, 5e6, 2.5e6])

    # Independent Gaussian projection and weighted variance of the two apparent diffusivities.
    first_app = np.sum((directions @ first) * directions, axis=1)
    second_app = np.sum((directions @ second) * directions, axis=1)
    mean_app = (1 - fraction) * first_app + fraction * second_app
    variance = fraction * (1 - fraction) * (second_app - first_app) ** 2

    log_signal = np.stack([
        np.log(kurtosis.tensor(shell, directions, mean, kurtosis_tensor)) for shell in b
    ])
    weighting = b[:, None]
    expected = -weighting * mean_app + weighting ** 2 * variance / 2
    np.testing.assert_allclose(log_signal, expected, rtol=0, atol=3e-16)
    log_mixture = _mixture_log_signal(weighting, first_app, second_app, fraction)
    _assert_third_order_error(log_signal[:, :2], log_mixture[:, :2])


def test_b_zero_and_negative_apparent_kurtosis():
    b = [0.0, 1e9]
    diffusivity = 1e-9
    signal = kurtosis.directional(b, diffusivity, -1.5)
    np.testing.assert_allclose(signal, np.exp([0.0, -1.25]), rtol=1e-15, atol=0)

    # A zero b-vector at b = 0 is valid and produces unit attenuation.
    assert kurtosis.tensor(0.0, [[0.0, 0.0, 0.0]], np.eye(3) * diffusivity, np.ones((3, 3, 3, 3)))[0] == 1
