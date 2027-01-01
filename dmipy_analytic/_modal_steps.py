"""A diffusion operator and a field played in the slow modes alone, each run of equal field one exact step: what
:class:`dmipy_analytic.bloch_torrey.BlochTorrey1D` and :class:`dmipy_analytic.permeable_shell.PermeableShell` do for ``"auto"``.

On the modes ``U`` of the diffusion operator the magnetisation obeys ``dc/dt = [diag(lam) - W - i gamma G X] c``, ``W`` and ``X`` the relaxation with
the off-resonance and the position between the modes. Fast modes hold next to nothing: the field feeds them weakly and they decay at once. So
the slowest few are kept, and more are taken until the answer stands still. A run of equal field is one matrix exponential, without a split
and without an error of the step. Where the runs hold many amplitudes their steps are one Chebyshev series in ``gamma G tau``, in which the
exponential is entire: one table serves every strength and every waveform."""
from __future__ import annotations

from math import ceil
from typing import NamedTuple

import numpy as np

LONGEST_REACH = 40.0
"""The largest phase (rad) across the interval that one table spans; a longer run is made of equal parts."""

ROUNDING = 1e-13
"""The change of a signal below which it stands still whatever its loss."""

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


def _line(row):
    """The direction (axes,) all gradients ``row`` (steps, axes) of a waveform lie along, or None where it turns; the first axis without one."""
    largest = row[np.argmax(np.sum(row ** 2, axis=1))]
    size = np.linalg.norm(largest)
    if size == 0:
        return np.eye(row.shape[1])[0]
    line = largest / size * (1.0 if largest[np.flatnonzero(largest)[0]] > 0 else -1.0)       # the same for a waveform and its reverse
    return line if np.abs(row - np.outer(row @ line, line)).max() <= 1e-14 * size else None


def by_direction(rows):
    """``[(direction, rows)]`` of the waveforms ``rows`` (rows, steps, axes): those of one direction together, for they share their matrices, and
    each that turns alone, its direction None."""
    groups: dict = {}
    for k, row in enumerate(rows):
        line = _line(row)
        groups.setdefault(k if line is None else tuple(np.round(line, 12)), (line, []))[1].append(k)
    return list(groups.values())


class Operator(NamedTuple):
    """What acts on the kept modes: ``lam`` (modes,) their rates (<= 0), ``W`` the relaxation with ``i`` times the off-resonance, and ``turn``
    what a phase gradient of one rad/m does to them: ``-i`` times the position between them, measured from ``centre`` and nowhere further off
    than ``half_width``. Where the position joins modes of opposite parity only, the ``odd`` ones held as ``i`` times a real number make
    ``turn`` real, and the whole calculation with it (:func:`real_turn`)."""
    lam: np.ndarray
    W: np.ndarray
    turn: np.ndarray
    centre: float
    half_width: float
    odd: np.ndarray | None = None


def real_turn(X, odd):
    """``-i X`` on modes of which the ``odd`` (modes, bool) are held as ``i`` times a real number."""
    return np.where(odd[:, None], -X, X) * (odd[:, None] != odd[None, :])


class _Steps:
    """The steps of one :class:`Operator`. ``peak`` is the largest ``gamma G tau`` (rad/m) of one step, ``kicks``
    ``{steps: every gamma G tau a run of that many steps plays}``."""

    def __init__(self, operator, tau, peak, kicks):
        self.lam, self.turn, self.half_width = operator.lam, operator.turn, operator.half_width
        self.tau, self.peak, self.kicks = tau, peak, kicks
        self.still = np.diag(operator.lam) - operator.W if np.any(operator.W) else None      # None: without a gradient every mode just decays
        self.made = {}

    def _less_one(self, steps, kicks):
        """``exp - 1`` of ``steps`` steps at each of ``kicks`` a step."""
        base = np.diag(self.lam) if self.still is None else self.still
        return expm1(steps * (self.tau * base + np.asarray(kicks)[:, None, None] * self.turn))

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


def _conjugate(c, odd):
    return np.conj(c) if odd is None else np.where(odd[:, None], -c, c)


def play(operators, start, G, dt, gamma, *, flips=frozenset(), changes=(), carry=(), played=None):
    """The coefficients ``(modes, rows)`` after the waveforms ``G`` (rows, steps; T/m) from ``start`` (modes,).

    The first of ``operators`` acts from the excitation; ``operators[j + 1]`` takes over at the start of step ``changes[j]``, the state carried
    into its modes by ``carry[j]``. ``flips`` are the steps before which a 180 conjugates the magnetisation; the modes are real. ``played``
    are the runs ``[(start, length)]`` in units of ``dt``, found in ``G`` where not stated."""
    played = runs(G, {*flips, *changes}) if played is None else played
    kicks = {n: gamma * dt * np.unique(G[:, [first for first, length in played if length == n]]) for n in {length for _, length in played}}
    peak = gamma * dt * float(np.abs(G).max(initial=0.0))
    steps, at = _Steps(operators[0], dt, peak, kicks), 0
    real = not any(np.iscomplexobj(o.turn) or np.iscomplexobj(o.W) for o in operators)
    c = np.asarray(start).astype(float if real else complex)[:, None] * np.ones((1, G.shape[0]))
    for first, length in played:
        if first in flips:
            c = _conjugate(c, operators[at].odd)
        while at < len(changes) and changes[at] <= first:
            c = carry[at] @ c
            at += 1
            steps = _Steps(operators[at], dt, peak, kicks)
        kick = gamma * dt * G[:, first]
        c = steps(c, length, kick)
        if operators[at].centre:                                                # the centre's phase is a number a row, no matrix
            c = c * np.exp(-1j * operators[at].centre * length * kick)
    return _conjugate(c, operators[at].odd) if G.shape[1] in flips else c


def settle(run, first, most, every, tolerance, rounding):
    """``run(modes)`` with more modes until its signals stand still: ``run`` gives ``(answer, signals, their loss)``. All ``every`` modes where
    the slowest ``most`` of them do not suffice and ``every`` is no more than that, else None."""
    last = (lambda: run(every)[0]) if every <= most else (lambda: None)
    if 3 * first > 2 * most:
        return last()
    modes, before = first, run(first)[1]
    while (modes := modes * 3 // 2) < min(most, every):
        answer, now, loss = run(modes)
        if np.all(np.abs(now - before) <= 4.0 * np.maximum(tolerance * loss, rounding)):      # half as many modes again leave about an eighth of the error
            return answer
        before = now
    return last()
