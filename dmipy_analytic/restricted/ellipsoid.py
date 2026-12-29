r"""Diffusion inside an impermeable ellipsoid with three free half axes, under any gradient waveform: the Bloch-Torrey
equation solved to a stated accuracy.

**The method.** Measured in its own half axes, ``x_c = a_c u_c``, an ellipsoid is the unit ball in which the
diffusivity is ``D / a_c^2`` along the axis ``c``. In its weak form the Bloch-Torrey equation on that ball reads

    d/dt <v, m> = - sum_c (D / a_c^2) <d_c v, d_c m> - i gamma sum_c g_c a_c <v, u_c m>

for every smooth ``v``. The reflecting wall is the natural condition of this form: no boundary term is left. ``m`` is
expanded in the polynomials of total degree at most ``n``, orthonormal on the ball, ``(n + 1)(n + 2)(n + 3) / 6`` of
them. Every integral is one of a polynomial and is taken exactly, so the degree is the only approximation. The
magnetisation is smooth, so the error falls faster than any power of ``n``. No root is searched and none can be missed.
A sphere is the case of equal half axes.

**What it needs.** The half axes in metres, the diffusivity in m^2/s, the effective gradient in T/m in the frame of the
axes, constant over each step. The form needs scipy (the ``special`` extra), imported inside it.

**How far it reaches.** What counts is the phase a pulse of the duration ``delta`` winds between the centre and the
surface, ``s = gamma delta sqrt(sum_c (g_c a_c)^2)``, not the shape: long cigars and flat pancakes settle like spheres.
Tried on random half axes between 1 and 100 um and random directions, at the tolerance 1e-5: every pair of pulses up to
``s = 9`` settled. Above ``s = 10`` pulses that are short for the pore (``D delta`` below about 0.02 of the square of the
longest half axis) are refused by name (:class:`DegreeNotSettled`), and longer ones settled up to the ``s = 25`` tried,
where little signal is left. The time goes with the cube of the number of polynomials: below a second up to the degree
10, a minute or two at the degree 18 (one thread).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre

from .._extras import need
from ..constants import GAMMA

__all__ = ["EllipsoidPore", "EllipsoidSignal", "DegreeNotSettled", "DEGREES"]

DEGREES = (4, 6, 8, 10, 12, 14, 16, 18)
"""The polynomial degrees tried one after the other; the last has 1330 polynomials."""


class DegreeNotSettled(RuntimeError):
    """The signal still moved by more than the tolerance at the highest degree of :data:`DEGREES`."""


@dataclass(frozen=True)
class EllipsoidSignal:
    """The signal ``value`` (complex, one without a gradient), the ``degree`` of the polynomials it was read at, and the
    ``change`` from the degree before it."""

    value: complex
    degree: int
    change: float


@lru_cache(maxsize=None)
def _unit_ball(degree):
    """``(stiffness, place, start)`` on the unit ball in an orthonormal basis of the polynomials up to ``degree``:
    ``<d_c v, d_c m>`` and ``<v, u_c m>`` for each axis ``c``, and the even density."""
    roots_jacobi = need("scipy.special").roots_jacobi
    n_nodes = degree + 2                                              # Gauss: exact to degree 2 n_nodes - 1
    r, weight_r = roots_jacobi(n_nodes, 0, 2)
    r, weight_r = (r + 1) / 2, weight_r / 8                           # the weight r^2 dr on [0, 1]
    cos_theta, weight_theta = legendre.leggauss(n_nodes)
    n_phi = 2 * degree + 3
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    rr, cc, ff = (a.ravel() for a in np.meshgrid(r, cos_theta, phi, indexing="ij"))
    ss = np.sqrt(1 - cc**2)
    points = np.stack([rr * ss * np.cos(ff), rr * ss * np.sin(ff), rr * cc])
    weights = weight_r[:, None, None] * weight_theta[None, :, None] * np.full(n_phi, 2 * np.pi / n_phi)
    root = np.sqrt(weights.ravel())
    powers = np.array([(i, j, t - i - j) for t in range(degree + 1) for i in range(t + 1) for j in range(t - i + 1)])
    unit = np.eye(degree + 1)
    value = [legendre.legvander(p, degree) for p in points]
    slope = [np.stack([legendre.legval(p, legendre.legder(row)) if i else np.zeros_like(p)
                       for i, row in enumerate(unit)], axis=1) for p in points]

    def products(differentiated=None):
        out = root[:, None]
        for axis in range(3):
            out = out * (slope if axis == differentiated else value)[axis][:, powers[:, axis]]
        return out

    basis, triangle = np.linalg.qr(products())
    stiffness = []
    for axis in range(3):
        gradient = np.linalg.solve(triangle.T, products(axis).T)
        stiffness.append(gradient @ gradient.T)
    place = [basis.T @ (p[:, None] * basis) for p in points]
    return stiffness, place, (basis.T @ root) / np.linalg.norm(root)


def _positive(name, value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, not {value!r}")
    return float(value)


class EllipsoidPore:
    """Water in a closed, reflecting ellipsoid.

    Parameters
    ----------
    half_axes : array_like, shape (3,)
        The half axes along x, y and z, in m (half the diameter: a sphere of 8 um has ``[4e-6] * 3``).
    D : float
        The diffusivity, m^2/s.
    """

    def __init__(self, half_axes, D):
        axes = np.asarray(half_axes, float)
        if axes.shape != (3,) or not np.isfinite(axes).all() or np.any(axes <= 0):
            raise ValueError("half_axes must be three positive finite lengths in m")
        self.half_axes, self.D = axes, _positive("D", D)

    def _at(self, degree, pieces):
        expm = need("scipy.linalg").expm
        expm_multiply = need("scipy.sparse.linalg").expm_multiply
        stiffness, place, start = _unit_ball(degree)
        rates, turn = np.linalg.eigh(sum(self.D / a**2 * k for a, k in zip(self.half_axes, stiffness)))
        position = [a * (turn.T @ x @ turn) for a, x in zip(self.half_axes, place)]
        start = turn.T @ start
        state = start.astype(complex)
        for duration, vector in pieces:
            if not vector.any():
                state = np.exp(-rates * duration) * state
                continue
            generator = -1j * GAMMA * duration * sum(g * x for g, x in zip(vector, position))
            generator[np.diag_indices_from(generator)] -= rates * duration
            # one long step of a large basis: the matrix exponential is cheaper than its action on the state
            stiff = rates[-1] * duration > 2 * len(rates)
            state = expm(generator) @ state if stiff else expm_multiply(generator, state)
        return complex(start @ state)

    def signal(self, g, dt, *, tolerance=1e-5):
        """The signal at the end of a waveform, as :class:`EllipsoidSignal`.

        Parameters
        ----------
        g : array_like, shape (n_t, 3)
            The effective gradient, T/m, along the ellipsoid's own axes, constant over each step (the sign of each lobe
            after a refocusing pulse folded in). For a turned pore turn the gradient instead.
        dt : float or array_like, shape (n_t,)
            The duration of every step, or of each, s. Equal steps in a row are played as one.
        tolerance : float
            The degree is raised until the signal moves by at most this twice in a row. A smooth waveform is the
            caller's to cut into steps: that error is not in ``change``.

        Raises
        ------
        DegreeNotSettled
            When the last degree of :data:`DEGREES` still moves the signal by more than ``tolerance``.
        """
        g = np.asarray(g, float)
        if g.ndim != 2 or g.shape[1] != 3 or len(g) == 0 or not np.isfinite(g).all():
            raise ValueError("g must be a finite array of shape (n_t, 3) with at least one step")
        steps = np.asarray(dt, float)
        if steps.shape not in ((), (len(g),)) or not np.isfinite(steps).all() or np.any(steps <= 0):
            raise ValueError("dt must be one positive finite duration in s, or one for each step of g")
        tolerance = _positive("tolerance", tolerance)
        steps = np.broadcast_to(steps, len(g))
        first = np.flatnonzero(np.r_[True, np.any(g[1:] != g[:-1], axis=1)])
        pieces = list(zip(np.add.reduceat(steps, first), g[first]))
        previous = self._at(DEGREES[0], pieces)
        settled, change = 0, np.inf
        for degree in DEGREES[1:]:
            value = self._at(degree, pieces)
            change = abs(value - previous)
            settled = settled + 1 if change <= tolerance else 0
            if settled == 2:
                return EllipsoidSignal(value, degree, change)
            previous = value
        raise DegreeNotSettled(f"the signal still moved by {change:.3g} at degree {DEGREES[-1]} (tolerance {tolerance:.3g}): the "
                               "phase turns too often across this pore for these polynomials")
