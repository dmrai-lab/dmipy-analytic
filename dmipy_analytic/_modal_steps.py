"""A diffusion operator and a field played in the slow modes alone, each run of equal field one exact step: what
:class:`dmipy_analytic.bloch_torrey.BlochTorrey1D` does for ``sub_steps="auto"``.

On the modes ``U`` of the diffusion operator the magnetisation obeys ``dc/dt = [diag(lam) - W - i gamma G X] c``, ``W`` and ``X`` the relaxation with
the off-resonance and the position between the modes. Fast modes hold next to nothing: the field feeds them weakly and they decay at once. So
the slowest few are kept, and more are taken until the answer stands still. A run of equal field is one matrix exponential, without a split
and without an error of the step. Where the runs hold many amplitudes their steps are one Chebyshev series in ``gamma G tau``, in which the
exponential is entire: one table serves every strength and every waveform."""
from __future__ import annotations

from math import ceil

import numpy as np

LONGEST_REACH = 40.0
"""The largest phase (rad) across the interval that one table spans; a longer run is made of equal parts."""

_PADE = (64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0, 129060195264000.0, 10559470521600.0,
         670442572800.0, 33522128640.0, 1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0)
"""Higham NJ (2005), SIAM J. Matrix Anal. Appl. 26:1179: the (13, 13) approximant, exact to rounding for a 1-norm up to 5.37."""


def expm1(A):
    """``exp(A) - 1`` of a stack of matrices ``(..., n, n)``, by scaling and squaring. Water that crosses a small pore many times within
    a step loses next to nothing while its fast modes die at once: squared as ``exp(A)``, the 1 of the slow mode would carry the
    rounding of the fast ones, thousands of times the loss."""
    norm = float(np.abs(A).sum(-2).max(initial=0.0))
    halvings = max(0, ceil(np.log2(norm / 5.37))) if norm > 0 else 0
    A = A / 2.0 ** halvings
    b, one = _PADE, np.eye(A.shape[-1])
    A2 = A @ A
    A4 = A2 @ A2
    A6 = A4 @ A2
    odd = A @ (A6 @ (b[13] * A6 + b[11] * A4 + b[9] * A2) + b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * one)
    even = A6 @ (b[12] * A6 + b[10] * A4 + b[8] * A2) + b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * one
    F = np.linalg.solve(even - odd, 2.0 * odd)
    for _ in range(halvings):
        F = 2.0 * F + F @ F
    return F


def nodes_for(reach):
    """The Chebyshev nodes that hold ``exp(i reach y)``, ``|y| <= 1``, to rounding: the Bessel function of that order is below it."""
    return int(ceil(reach + 12.0 + 8.0 * reach ** (1.0 / 3.0)))


def runs(G, cuts):
    """``[(start, length)]`` of the runs in which no row of ``G`` (rows, steps) changes and no step of ``cuts`` begins."""
    steps = G.shape[1]
    change = set((np.flatnonzero(np.any(G[:, 1:] != G[:, :-1], axis=0)) + 1).tolist()) | {k for k in cuts if 0 < k < steps}
    bounds = [0, *sorted(change), steps]
    return [(a, b - a) for a, b in zip(bounds, bounds[1:], strict=False)]


class _Steps:
    """The steps of one operator on its slowest modes: ``W`` and ``X`` (modes, modes), ``peak`` the largest ``gamma G tau`` (rad/m) of one
    step, ``kicks`` ``{steps: every gamma G tau a run of that many steps plays}``."""

    def __init__(self, lam, W, X, tau, peak, half_width, kicks):
        self.lam, self.X, self.tau, self.peak, self.half_width, self.kicks = lam, X, tau, peak, half_width, kicks
        self.still = np.diag(lam) - W if np.any(W) else None                # None: without a gradient every mode just decays
        self.made = {}

    def _less_one(self, steps, kicks):
        """``exp - 1`` of ``steps`` steps at each of ``kicks`` a step."""
        base = np.diag(self.lam) if self.still is None else self.still
        return expm1(steps * (self.tau * base - 1j * np.asarray(kicks)[:, None, None] * self.X))

    def _make(self, steps):
        """``(parts, kicks, matrices)``: a matrix for every kick these runs play, or ``(parts, None, table)`` where a table takes fewer."""
        reach = steps * self.peak * self.half_width
        parts = max(1, ceil(reach / LONGEST_REACH))
        nodes, kicks = nodes_for(reach / parts), self.kicks[steps]
        if len(kicks) <= nodes:
            return 1, kicks, self._less_one(steps, kicks)
        angle = np.pi * (np.arange(nodes) + 0.5) / nodes
        weight = (2.0 / nodes) * np.cos(np.outer(np.arange(nodes), angle))
        weight[0] *= 0.5
        n = len(self.lam)                                                   # the orders side by side: one product for all
        table = np.tensordot(weight, self._less_one(steps / parts, self.peak * np.cos(angle)), 1)
        return parts, None, table.transpose(1, 0, 2).reshape(n, nodes * n)

    def __call__(self, c, steps, kick):
        """``c`` (modes, rows) a run of ``steps`` steps on, ``kick`` (rows,) the gradient's ``gamma G tau`` of one step."""
        if self.still is None and not np.any(kick):
            return np.exp(self.tau * steps * self.lam)[:, None] * c
        if steps not in self.made:
            self.made[steps] = self._make(steps)
        parts, kicks, made = self.made[steps]
        if kicks is not None:
            at = np.searchsorted(kicks, kick)
            out = c.copy()
            for k in np.unique(at):
                out[:, at == k] += made[k] @ c[:, at == k]
            return out
        nodes = made.shape[1] // len(self.lam)
        T = np.cos(np.arange(nodes)[:, None] * np.arccos(np.clip(kick / self.peak, -1.0, 1.0)))
        for _ in range(parts):
            c = c + made @ (T[:, None] * c).reshape(-1, c.shape[1])
        return c


def play(operators, places, rates, start, G, dt, gamma, *, flips, changes, modes):
    """The symmetrised state ``(states, rows)`` after the waveforms ``G`` (rows, steps; T/m), on the ``modes`` slowest modes of each operator.

    ``operators`` is a list of ``(lam, U)``, ``lam`` ascending (the slowest last); operator ``j + 1`` takes over at the start of step
    ``changes[j]``. ``places`` (states,) are the positions, ``rates`` (states,) the relaxation with ``i`` times the off-resonance, ``start`` the
    state at the excitation, ``flips`` the steps before which a 180 conjugates it."""
    centre = 0.5 * (places.min() + places.max())                            # the phase of the centre is a number a row, not a matrix
    peak = float(np.abs(G).max(initial=0.0)) * gamma * dt
    half_width = float(np.abs(places - centre).max())
    kept, bases = {}, [U[:, -modes:] for _, U in operators]
    played = runs(G, {*flips, *changes})
    kicks = {n: gamma * dt * np.unique(G[:, [first for first, length in played if length == n]]) for n in {length for _, length in played}}

    def steps_of(j):
        if j not in kept:
            U, lam = bases[j], operators[j][0][-modes:]
            kept[j] = _Steps(lam, U.T @ (rates[:, None] * U), U.T @ ((places - centre)[:, None] * U), dt, peak, half_width, kicks)
        return kept[j]
    at = 0
    c = (bases[0].T @ start).astype(complex)[:, None] * np.ones((1, G.shape[0]))
    for first, length in played:
        if first in flips:
            c = np.conj(c)                                                  # the modes are real
        while at < len(changes) and changes[at] <= first:
            c = bases[at + 1].T @ (bases[at] @ c)
            at += 1
        kick = gamma * dt * G[:, first]
        c = steps_of(at)(c, length, kick) * np.exp(-1j * centre * length * kick)
    if G.shape[1] in flips:
        c = np.conj(c)
    return bases[at] @ c
