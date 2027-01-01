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

from .. import _modal_steps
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
    ``change`` from the degree before it: numbers, or arrays ``(n_meas,)`` for many waveforms."""

    value: complex | np.ndarray
    degree: int | np.ndarray
    change: float | np.ndarray


@lru_cache(maxsize=None)
def _unit_ball(degree):
    """``(stiffness, place, start, odd)`` on the unit ball in an orthonormal basis of the polynomials up to ``degree``:
    ``<d_c v, d_c m>`` and ``<v, u_c m>`` for each axis ``c``, the even density, and which polynomials change sign through the centre."""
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
    return stiffness, place, (basis.T @ root) / np.linalg.norm(root), powers.sum(1) % 2 == 1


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

        self._kept = {}

    def _basis(self, degree):
        """``(rates, turn, start, odd)`` at a degree: the modes of this pore's diffusion, even and odd under the inversion through the centre apart,
        and what a gradient along each axis does to them (:func:`dmipy_analytic._modal_steps.real_turn`)."""
        if degree not in self._kept:
            stiffness, place, start, odd = _unit_ball(degree)
            diffusion = sum(self.D / a**2 * k for a, k in zip(self.half_axes, stiffness))
            rates, modes = np.empty(len(start)), np.zeros_like(diffusion)
            for part in (np.flatnonzero(~odd), np.flatnonzero(odd)):
                rates[part], modes[np.ix_(part, part)] = np.linalg.eigh(diffusion[np.ix_(part, part)])
            turn = np.stack([_modal_steps.real_turn(a * (modes.T @ x @ modes), odd) for a, x in zip(self.half_axes, place)])
            self._kept[degree] = rates, turn, modes.T @ start, odd
        return self._kept[degree]

    def _along(self, degree, direction, amplitudes, pieces):
        """The signals of waveforms along one ``direction``: ``amplitudes`` (rows, pieces; T/m), ``pieces`` their durations (s)."""
        rates, turn, start, odd = self._basis(degree)
        operator = _modal_steps.Operator(-rates, np.zeros(0), np.tensordot(direction, turn, 1), 0.0,
                                         float(np.linalg.norm(direction * self.half_axes)), odd)
        return start @ _modal_steps.play([operator], start, amplitudes, 1.0, GAMMA, played=list(enumerate(pieces)))

    def _turning(self, degree, vectors, pieces):
        """The signal of one waveform whose direction changes: ``vectors`` (pieces, 3; T/m)."""
        expm_multiply = need("scipy.sparse.linalg").expm_multiply
        rates, turn, start, _ = self._basis(degree)
        state, made = start, {}
        for duration, vector in zip(pieces, vectors, strict=True):
            if not vector.any():
                state = np.exp(-rates * duration) * state
                continue
            generator = GAMMA * duration * np.tensordot(vector, turn, 1)
            generator[np.diag_indices_from(generator)] -= rates * duration
            # one long step of a large basis: the matrix exponential is cheaper than its action on the state
            if rates.max() * duration > 2 * len(rates):
                key = (duration, *vector)
                if key not in made:
                    made[key] = _modal_steps.expm1(generator[None])[0]
                state = state + made[key] @ state
            else:
                state = expm_multiply(generator, state)
        return start @ state

    def _settled(self, read, rows, tolerance):
        """``(values, degrees, changes)`` of ``read(degree)``, ``rows`` signals, at the degree where each has stood still twice."""
        previous = read(DEGREES[0])
        settled, done = np.zeros(rows, int), np.zeros(rows, bool)
        values, degrees, changes = np.zeros(rows), np.zeros(rows, int), np.full(rows, np.inf)
        for degree in DEGREES[1:]:
            now = read(degree)
            change = np.abs(now - previous)
            settled = np.where(change <= tolerance, settled + 1, 0)
            values, degrees, changes = (np.where(done, old, new) for old, new in ((values, now), (degrees, degree), (changes, change)))
            done |= settled == 2
            if done.all():
                return values, degrees, changes
            previous = now
        raise DegreeNotSettled(f"the signal still moved by {changes[~done].max():.3g} at degree {DEGREES[-1]} (tolerance {tolerance:.3g}): "
                               "the phase turns too often across this pore for these polynomials")

    def signal(self, g, dt, *, tolerance=1e-5):
        """The signal at the end of a waveform, as :class:`EllipsoidSignal`.

        Parameters
        ----------
        g : array_like, shape (n_t, 3) or (n_meas, n_t, 3)
            The effective gradient, T/m, along the ellipsoid's own axes, constant over each step (the sign of each lobe
            after a refocusing pulse folded in). For a turned pore turn the gradient instead. Many waveforms in one call share what they
            can: those along one direction share every matrix, whatever their strengths.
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
        if g.ndim not in (2, 3) or g.shape[-1] != 3 or 0 in g.shape or not np.isfinite(g).all():
            raise ValueError("g must be a finite array of shape (n_t, 3), or (n_meas, n_t, 3), with at least one step")
        steps = np.asarray(dt, float)
        if steps.shape not in ((), g.shape[-2:-1]) or not np.isfinite(steps).all() or np.any(steps <= 0):
            raise ValueError("dt must be one positive finite duration in s, or one for each step of g")
        tolerance = _positive("tolerance", tolerance)
        rows = g.reshape(-1, *g.shape[-2:])
        first = np.array([k for k, _ in _modal_steps.runs(np.moveaxis(rows, 2, 1).reshape(-1, rows.shape[1]), ())])
        pieces = (steps * np.diff(np.r_[first, rows.shape[1]]) if steps.ndim == 0 else np.add.reduceat(steps, first)).tolist()
        rows = rows[:, first]
        value, degree, change = np.zeros(len(rows)), np.zeros(len(rows), int), np.zeros(len(rows))
        for line, members in _modal_steps.by_direction(rows):
            def read(n, line=line, mine=rows[members]):
                return np.array([self._turning(n, mine[0], pieces)]) if line is None else self._along(n, line, mine @ line, pieces)
            value[members], degree[members], change[members] = self._settled(read, len(members), tolerance)
        if g.ndim == 2:
            return EllipsoidSignal(complex(value[0]), int(degree[0]), float(change[0]))
        return EllipsoidSignal(value.astype(complex), degree, change)
