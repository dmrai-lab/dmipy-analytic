"""The JAX twins of the forms of :mod:`dmipy_analytic.restricted.matrix_method`, each held to its numpy definition.

The twin propagates the mode coefficients of a pore through a sampled gradient waveform by a Strang split in a
``jax.lax.scan``: half a step of diffusion (diagonal), a step of precession (diagonal in the eigenbasis of the position
matrix ``B``), half a step of diffusion. It is differentiable in the diffusivity and the gradient. The pore's
eigenvalues ``lam`` and position matrix ``B`` are those of :class:`dmipy_analytic.restricted.matrix_method.MatrixPore`
(they depend on the shape, the size and the number of modes, and not on the diffusivity), computed once on the host;
``float64`` (``jax_enable_x64``) is the reference precision.

**The split loses too much where water crosses the pore within one step.** At ``D dt / R^2`` of 0.2 the loss ``1 - S`` of a
cylinder is 4 per cent too high, at 5 more than eight times, though the signal looks right. With concrete inputs the step is
halved until the loss stands still, or the call is refused. A traced waveform cannot be measured: state the ``parts`` that
:func:`settled_parts` gives for a concrete one like it, or the steps are played as they stand, with the warning
``split_not_measured``. The numpy form is exact at every step.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..._strang import warn_unmeasured
from ...constants import GAMMA
from ...restricted.matrix_method import _SPLIT_LOSS_TOL, MatrixPore, _checked_modes, _physical_scalar, _real_array

__all__ = ["strang_signal", "settled_parts", "matrix_restricted_signal", "matrix_restricted_batch"]

#: The most parts a step is split into before the call is refused.
_MAX_PARTS = 256


def strang_signal(g_axis, dt, diffusivity, lam, beta, U):
    """The magnitude of the echo of the Strang-split propagation of one projected gradient schedule, for the pore's
    eigenvalues ``lam`` and the eigendecomposition ``B = U diag(beta) U^T`` of its position matrix.

    Parameters
    ----------
    g_axis : array_like, shape (n_t,)
        The gradient along the measured axis at each step, T/m.
    dt : float
        The step, s.
    diffusivity : float
        The diffusivity, m^2/s.
    lam : array_like, shape (N,)
        The eigenvalues of the Laplacian of the pore, 1/m^2 (``MatrixPore.lam``).
    beta, U : array_like
        The eigenvalues, shape ``(N,)``, and the eigenvectors, shape ``(N, N)``, of the pore's position matrix
        (``numpy.linalg.eigh(MatrixPore.B)``).
    """
    half = jnp.exp(-0.5 * dt * diffusivity * lam)
    rot = GAMMA * dt * beta
    Ut = U.T
    cdtype = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64
    c0 = jnp.zeros(lam.shape[0], dtype=cdtype).at[0].set(1.0 + 0.0j)

    def step(c, gk):
        c = half * c
        c = U @ (jnp.exp(-1j * gk * rot) * (Ut @ c))
        c = half * c
        return c, None

    cN, _ = jax.lax.scan(step, c0, g_axis)
    return jnp.abs(cN[0])


def _pore_modes(shape, size_m, n_modes):
    """``(lam, beta, U)`` of the pore on the host, as arrays of the active JAX precision."""
    pore = MatrixPore(shape, size_m, 1.0, n_modes=n_modes)                   # lam and B do not depend on D
    beta, U = np.linalg.eigh(pore.B)
    return jnp.asarray(pore.lam), jnp.asarray(beta), jnp.asarray(U)


def settled_parts(shape, g_axis, dt, D, size_m, *, n_modes):
    """Into how many equal parts each step of a concrete waveform must be split so that halving them once more moves the loss
    ``1 - S`` by no more than one part in a thousand, or the signal by less than the precision in use resolves: than the same steps
    round without a gradient, where nothing is lost. Refused by name above 256: use the numpy form, which takes the steps exactly."""
    g, modes = jnp.asarray(g_axis), _pore_modes(shape, size_m, n_modes)
    resolution = 64.0 * len(modes[0]) * float(jnp.finfo(modes[0].dtype).eps)
    value, parts, moved = strang_signal(g, dt, D, *modes), 1, 0.0
    while parts < _MAX_PARTS:
        parts *= 2
        finer = strang_signal(jnp.repeat(g, parts), dt / parts, D, *modes)
        moved = abs(float(finer) - float(value))
        if moved <= max(_SPLIT_LOSS_TOL * abs(1.0 - float(finer)), resolution):
            return parts
        at_rest = strang_signal(jnp.repeat(jnp.zeros_like(g), parts), dt / parts, D, *modes)
        if moved <= 2.0 * abs(1.0 - float(at_rest)):
            return parts
        value = finer
    raise ValueError(f"split_not_converged: a step of {float(dt):.3g} s is long for a {shape} of {float(size_m):.3g} m, and splitting "
                     f"it into {parts} still moves the signal by {moved:.2g}: use dmipy_analytic.restricted.matrix_method, "
                     "which takes the steps exactly")


def _parts_of(shape, g_axis, dt, D, size_m, n_modes, stated):
    """The parts of a step of a concrete waveform: the settled number, or the stated one where it is not smaller."""
    settled = settled_parts(shape, g_axis, dt, D, size_m, n_modes=n_modes)
    if stated is not None and stated < settled:
        raise ValueError(f"split_not_converged: parts={stated} splits a step of {float(dt):.3g} s too coarsely for a {shape} of "
                         f"{float(size_m):.3g} m; its loss stands still at {settled}")
    return settled if stated is None else stated


def matrix_restricted_signal(shape, g_axis, dt, D, size_m, *, n_modes=None, target_error=1e-4, return_info=False, parts=None):
    """Strang-split signal of a projected schedule, with measured mode selection and step for concrete inputs.

    Supply a static ``n_modes`` pair when tracing a cylinder or sphere with JAX. Its convergence can be checked
    before tracing with ``return_info=True`` on concrete inputs. Planes retain the fixed cosine truncation. A traced
    waveform is played with the ``parts`` stated for each of its steps, the number :func:`settled_parts` gives for a concrete one
    like it; without them at its own steps, whose error nothing measures, with the warning ``split_not_measured``. For a
    concrete waveform the parts are settled here, and fewer stated ones are refused.
    """
    if parts is not None and (isinstance(parts, bool) or int(parts) != parts or parts < 1):
        raise ValueError(f"parts is a positive integer, not {parts!r}")
    traced = any(isinstance(v, jax.core.Tracer) for v in (g_axis, dt, D))
    if shape == "plane" or traced:
        if shape != "plane" and (n_modes is None or return_info):
            raise ValueError("n_modes must be explicit under JAX tracing; check convergence on concrete inputs")
        if not traced:
            parts = _parts_of(shape, g_axis, dt, D, size_m, n_modes, parts)
        elif parts is None:
            warn_unmeasured("State parts: settled_parts gives them for a concrete waveform like it.")
            parts = 1
        result = strang_signal(jnp.repeat(jnp.asarray(g_axis), parts), dt / parts, D, *_pore_modes(shape, size_m, n_modes))
        return (result, None) if return_info else result

    g = _real_array("g_axis", g_axis)
    if g.ndim != 1 or len(g) == 0 or not np.all(np.isfinite(g)):
        raise ValueError("g_axis must be a finite non-empty projected waveform")
    dt = _physical_scalar("dt", dt)
    D = _physical_scalar("D", D, zero=True)
    size_m = _physical_scalar("size_m", size_m)

    def solve(pair, parts=1):
        return strang_signal(jnp.repeat(jnp.asarray(g), parts), dt / parts, D, *_pore_modes(shape, size_m, pair))

    result, info = _checked_modes(shape, g[:, None], float(dt), float(D), size_m, n_modes, target_error, solve)
    if np.any(g):
        # the modes were chosen at the steps as given; their check is repeated at the steps the loss needs
        parts = _parts_of(shape, g, dt, D, size_m, info.n_modes, parts)
        result, info = _checked_modes(shape, g[:, None], float(dt), float(D), size_m, info.n_modes, target_error,
                                      lambda pair: solve(pair, parts))
    return (jnp.asarray(result), info) if return_info else jnp.asarray(result)


def matrix_restricted_batch(shape, g_axes, dt, D, size_m, *, n_modes=None, target_error=1e-4, return_info=False, parts=None):
    """Strang-split signals over projected schedules, with optional per-schedule mode information; ``parts`` as in
    :func:`matrix_restricted_signal`, settled for each concrete schedule."""
    if any(isinstance(v, jax.core.Tracer) for v in (g_axes, dt, D)):
        def function(g):
            return matrix_restricted_signal(shape, g, dt, D, size_m, n_modes=n_modes,
                                            target_error=target_error, return_info=return_info, parts=parts)

        return jax.vmap(function)(jnp.asarray(g_axes))
    rows = [matrix_restricted_signal(shape, g, dt, D, size_m, n_modes=n_modes,
                                     target_error=target_error, return_info=True, parts=parts) for g in g_axes]
    signals = jnp.asarray([value for value, _ in rows])
    return (signals, tuple(info for _, info in rows)) if return_info else signals
