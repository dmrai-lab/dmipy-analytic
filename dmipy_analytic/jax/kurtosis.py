"""The JAX twins of :mod:`dmipy_analytic.kurtosis`."""

import jax.numpy as jnp

from ..kurtosis import _directional, _tensor

__all__ = ["directional", "tensor"]


def directional(b, diffusivity, kurtosis):
    """The twin of :func:`dmipy_analytic.kurtosis.directional`."""
    b, diffusivity, kurtosis = jnp.asarray(b), jnp.asarray(diffusivity), jnp.asarray(kurtosis)
    return _directional(jnp, b, diffusivity, kurtosis)


def tensor(b, direction, diffusion_tensor, kurtosis_tensor):
    """The twin of :func:`dmipy_analytic.kurtosis.tensor`."""
    b, direction = jnp.asarray(b), jnp.asarray(direction)
    diffusion_tensor, kurtosis_tensor = jnp.asarray(diffusion_tensor), jnp.asarray(kurtosis_tensor)
    return _tensor(jnp, b, direction, diffusion_tensor, kurtosis_tensor)
