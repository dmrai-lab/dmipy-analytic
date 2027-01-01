"""The JAX twin of :func:`dmipy_analytic._gaussian_phase.mode_integral`, shared by the cylinder and the sphere."""
import math

import jax
import jax.numpy as jnp

from .._gaussian_phase import SERIES_TERMS


def step_weights(z):
    """The twin of :func:`dmipy_analytic._gaussian_phase.step_weights`: ``phi_1`` and ``phi_2``."""
    small = z < 1.0
    near, far = jnp.where(small, z, 0.0), jnp.where(small, 1.0, z)          # each branch only sees its own side
    phi_3 = 0.0
    for k in range(SERIES_TERMS - 1, -1, -1):
        phi_3 = 1.0 / math.factorial(k + 3) - near * phi_3
    phi_2 = 0.5 - near * phi_3
    phi_1 = jnp.where(small, 1.0 - near * phi_2, -jnp.expm1(-far) / far)
    return phi_1, jnp.where(small, phi_2, (1.0 - phi_1) / far)


def mode_integral(G, dt, rate):
    """The twin of :func:`dmipy_analytic._gaussian_phase.mode_integral`: ``G`` (..., n_t) and ``rate`` (..., K) broadcast; the recursion is a
    ``jax.lax.scan`` over the steps."""
    z = rate * dt
    phi_1, phi_2 = step_weights(z)
    decay, one, own = jnp.exp(-z), dt * phi_1, dt ** 2 * phi_2
    G = G.astype(jnp.result_type(G, decay, float))
    nothing = jnp.zeros(jnp.broadcast_shapes(G.shape[:-1] + (1,), jnp.shape(rate)), G.dtype)

    def step(carry, g):
        memory, total = carry
        g = g[..., None]
        return (memory * decay + g * one, total + g * (g * own + one * memory)), None

    (_, total), _ = jax.lax.scan(step, (nothing, nothing), jnp.moveaxis(G, -1, 0))
    return 2.0 * total
