"""The JAX twins of :mod:`dmipy_analytic.kurtosis`."""

import jax.numpy as jnp

from ..kurtosis import _directional, _tensor

__all__ = ["directional", "tensor"]


def directional(b, diffusivity, kurtosis):
    """The twin of :func:`dmipy_analytic.kurtosis.directional`."""
    return _directional(jnp, b, diffusivity, kurtosis)


def tensor(b, direction, diffusion_tensor, kurtosis_tensor):
    """The twin of :func:`dmipy_analytic.kurtosis.tensor`."""
    return _tensor(jnp, b, direction, diffusion_tensor, kurtosis_tensor)
