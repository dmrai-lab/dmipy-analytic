"""The JAX twins of the Gaussian forms of :mod:`dmipy_analytic.dde`.

The restricted-pore form of that module is a scipy matrix exponential of a mode basis built on the host, not a jit-able
form, and has no twin here (the Strang-split twin of the single-axis signal is in
:mod:`dmipy_analytic.jax.restricted.matrix_method`)."""
import jax
import jax.numpy as jnp

from ..dde import _btensor, _check_plane, _check_shapes, dde_b_value
from .gaussian import tensor_btensor

__all__ = ["dde_btensor", "gaussian_dde"]


def dde_btensor(psi, g, delta, Delta, n1, plane_normal):
    """The twin of :func:`dmipy_analytic.dde.dde_btensor`."""
    # Value checks (non-zero, perpendicular) need concrete numbers: made when the directions are concrete (eager), and
    # only the static shape check under jit / vmap / grad, where they are traced.
    if isinstance(n1, jax.core.Tracer) or isinstance(plane_normal, jax.core.Tracer):
        _check_shapes(n1, plane_normal)
    else:
        _check_plane(n1, plane_normal)
    psi = jnp.atleast_1d(jnp.asarray(psi))
    return _btensor(jnp, psi, dde_b_value(g, delta, Delta), jnp.asarray(n1), jnp.asarray(plane_normal))


def gaussian_dde(psi, g, delta, Delta, diffusion_tensor, n1, plane_normal):
    """The twin of :func:`dmipy_analytic.dde.gaussian_dde`."""
    B = dde_btensor(psi, g, delta, Delta, n1, plane_normal)
    return tensor_btensor(B, jnp.asarray(diffusion_tensor))
