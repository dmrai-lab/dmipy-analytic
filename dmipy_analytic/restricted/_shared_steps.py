"""Many signals of closed pores at once, each step exact: what :mod:`dmipy_analytic.restricted.matrix_method` calls for a batch and
for a gradient that turns.

A column is one signal. In units of the pore's radius ``a`` a run of constant gradient of
duration ``tau`` takes the mode coefficients through ``exp(-(x L + i s B))``, ``x = D tau / a^2`` and ``s = gamma g a tau``: ``L`` and ``B`` are
the same for every pore of a shape, and the columns of one pore differ in ``s`` alone. The exponential is entire in ``s``, so ONE Chebyshev
table a run length serves every strength and every waveform of that pore, to rounding
(:func:`dmipy_analytic.restricted.matrix_method._table_nodes` gives the nodes and the bound).

**Real numbers.** ``B`` joins angular orders of opposite parity only. With the odd orders held as ``i`` times a real number the
generator is real, ``[[-x L_e, s B_eo], [-s B_oe, -x L_o]]``; its diagonal blocks are even in ``s`` and the others odd, so half the nodes
and half the products suffice, and the echo is real.

**A gradient that turns** is the same step in a turned frame. The state is turned until the gradient lies along the polar axis (ball) or
the ``x`` axis (cylinder), stepped with the same table, and turned on to the next direction. Turning is exact and costs no
exponential: about the polar axis it mixes the pair ``cos m phi``, ``sin m phi``; any other turn of a ball is made of those and one fixed
quarter turn. In the frame of the gradient a ball's orders ``m`` do not mix, and each has its own small table."""
from collections import Counter
from functools import lru_cache, reduce
from math import ceil, gcd

import numpy as np

from .._extras import need

LONGEST_REACH = 40.0
"""The largest phase (rad) one table spans; a longer run is made of equal parts."""

EXPONENTIAL_IN_PRODUCTS = 30.0
"""What one matrix exponential costs, in products of its matrix with another."""


class _Family:
    """States that the step mixes among themselves: ``lam`` their decay (unit pore), ``B`` the position between them, ``odd`` their parity."""

    def __init__(self, lam, B, odd):
        self.lam, self.e, self.o = lam, np.flatnonzero(~odd), np.flatnonzero(odd)
        self.B_eo = B[np.ix_(self.e, self.o)]

    def table(self, x, peak, nodes):
        """The Chebyshev series of the real step on ``|s| <= peak``: two matrices, each the orders of one parity side by side, for the
        even and for the odd states."""
        half = np.cos(np.pi * (np.arange(nodes // 2) + 0.5) / nodes)
        ne, no = len(self.e), len(self.o)
        K = np.zeros((len(half), ne + no, ne + no))
        diagonal = np.arange(ne + no)
        K[:, diagonal, diagonal] = -x * np.concatenate([self.lam[self.e], self.lam[self.o]])
        K[:, :ne, ne:] = (peak * half)[:, None, None] * self.B_eo
        K[:, ne:, :ne] = -(peak * half)[:, None, None] * self.B_eo.T
        P = need("scipy.linalg").expm(K)
        weight = (4.0 / nodes) * np.cos(np.outer(np.arange(nodes), np.arccos(half)))
        weight[0] *= 0.5
        even, odd = weight[0::2], weight[1::2]

        def side_by_side(w, block):
            return np.tensordot(w, block, 1).transpose(1, 0, 2).reshape(block.shape[1], len(w) * block.shape[2])
        return (np.hstack([side_by_side(even, P[:, :ne, :ne]), side_by_side(odd, P[:, :ne, ne:])]),
                np.hstack([side_by_side(even, P[:, ne:, ne:]), side_by_side(odd, P[:, ne:, :ne])]))

    def step(self, table, T, V):
        """``V`` (states, columns) one run on; ``T`` (nodes, columns) the Chebyshev polynomials at each column's ``s``."""
        Ve, Vo, even, odd = V[self.e], V[self.o], T[0::2, None], T[1::2, None]
        columns = V.shape[1]

        def weighted(first, second):
            return np.concatenate([(even * first).reshape(len(even) * len(first), columns),
                                   (odd * second).reshape(len(odd) * len(second), columns)])
        out = np.empty_like(V)
        out[self.e] = table[0] @ weighted(Ve, Vo)
        out[self.o] = table[1] @ weighted(Vo, Ve)
        return out


@lru_cache(maxsize=16)
def _quarter_turns(l_max):
    """For each degree ``l`` the matrix of the turn that takes the polar axis to ``y``, on real harmonics (``m < 0``: ``sin |m| phi``)."""
    lpmv = need("scipy.special").lpmv
    rng = np.random.default_rng(0)
    p = rng.normal(size=(8 * l_max + 24, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]

    def harmonics(l, q):
        phi, z = np.arctan2(q[:, 1], q[:, 0]), np.clip(q[:, 2], -1.0, 1.0)
        rows = []
        for m in range(-l, l + 1):
            k = abs(m)
            scale = np.exp(-0.5 * np.sum(np.log(np.arange(l - k + 1, l + k + 1))))
            rows.append(scale * lpmv(k, l, z) * (1.0 if m == 0 else np.sqrt(2.0) * (np.cos(k * phi) if m > 0 else np.sin(k * phi))))
        return np.array(rows).T
    back = np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)                 # the inverse turn: y goes to the polar axis
    turns = []
    for l in range(l_max + 1):
        M = np.linalg.lstsq(harmonics(l, p), harmonics(l, back), rcond=None)[0]
        U, _, Vt = np.linalg.svd(M)                                        # orthogonal to rounding
        turns.append(U @ Vt)
    return turns


class _OneAxis:
    """A gradient of fixed direction: the basis of :class:`dmipy_analytic.restricted.matrix_method.MatrixPore`."""

    def __init__(self, shape, modes, lam, B):
        order = np.arange(len(lam)) if shape == "plane" else np.arange(len(lam)) // modes[1]
        self.families = [_Family(lam, B, order % 2 == 1)]
        self.lam = lam

    def start(self, columns):
        V = np.zeros((len(self.lam), columns))
        V[0] = 1.0
        return V

    def turned(self, V, was, now):
        return V

    def decayed(self, V, x):
        return np.exp(-x * self.lam)[:, None] * V

    def stepped(self, V, tables, T):
        return self.families[0].step(tables[0], T, V)

    def ground(self, V):
        return V[0]


class _Turning:
    """A gradient that turns. The state is ``V[l, l_max + m, n, column]``, ``cos m phi`` for ``m >= 0`` and ``sin |m| phi`` below; a cylinder has
    no ``l``. ``was`` and ``now`` are the directions as ``(polar, azimuth)``."""

    def __init__(self, shape, modes, lam, B):
        self.sphere = shape == "sphere"
        self.angular, self.radial = angular, radial = modes
        lam = lam.reshape(angular + 1, radial)
        order = np.repeat(np.arange(angular + 1), radial)
        self.m = np.arange(-angular, angular + 1)
        if self.sphere:
            self.lam = np.broadcast_to(lam[:, None, :], (angular + 1, len(self.m), radial))[..., None]
            self.families = []
            for m in range(angular + 1):
                keep = order >= m
                lower = np.minimum(order[:, None], order[None, :]) + 1.0
                B_m = B * np.sqrt(np.maximum(lower ** 2 - m ** 2, 0.0)) / lower
                self.families.append(_Family(lam.ravel()[keep], B_m[np.ix_(keep, keep)], order[keep] % 2 == 1))
            self.quarter = _quarter_turns(angular)
        else:
            self.lam = lam[np.abs(self.m)][..., None]
            keep = order >= 1
            self.families = [_Family(lam.ravel(), B, order % 2 == 1),
                             _Family(lam.ravel()[keep], B[np.ix_(keep, keep)], order[keep] % 2 == 1)]

    def start(self, columns):
        V = np.zeros(self.lam.shape[:-1] + (columns,))
        V[(0, self.angular, 0) if self.sphere else (self.angular, 0)] = 1.0
        return V

    def _about_axis(self, V, angle):
        """Turned by ``angle`` (columns,) about the polar axis."""
        m = np.abs(self.m)[:, None] * angle
        sign = np.where(self.m >= 0, -1.0, 1.0)[:, None]
        cos, sin = np.cos(m)[:, None, :], (sign * np.sin(m))[:, None, :]
        return cos * V + sin * (V[:, ::-1] if self.sphere else V[::-1])

    def _quarter(self, V, back):
        out = np.zeros_like(V)
        for l, M in enumerate(self.quarter):
            own = slice(self.angular - l, self.angular + l + 1)
            part = V[l, own]
            out[l, own] = ((M.T if back else M) @ part.reshape(2 * l + 1, -1)).reshape(part.shape)
        return out

    def turned(self, V, was, now):
        """From the frame of the direction ``was`` (None: the start, which no turn changes) to the frame of ``now``."""
        if was is None or np.array_equal(was, now):
            return V
        if not self.sphere:
            return self._about_axis(V, was[1] - now[1])
        V = self._quarter(self._about_axis(self._quarter(V, back=True), was[0]), back=False)
        V = self._about_axis(V, was[1] - now[1])
        return self._quarter(self._about_axis(self._quarter(V, back=True), -now[0]), back=False)

    def decayed(self, V, x):
        return np.exp(-x * self.lam) * V

    def stepped(self, V, tables, T):
        columns = V.shape[-1]
        both = np.concatenate([T, T], axis=1)
        out = np.empty_like(V)
        c = self.angular
        for m, (family, table) in enumerate(zip(self.families, tables, strict=True)):
            if not self.sphere:                       # the cosines, then the sines
                part = V[c:] if m == 0 else V[:c][::-1]
                new = family.step(table, T, part.reshape(-1, columns)).reshape(part.shape)
                if m == 0:
                    out[c:] = new
                else:
                    out[:c] = new[::-1]
            elif m == 0:
                part = V[:, c]
                out[:, c] = family.step(table, T, part.reshape(-1, columns)).reshape(part.shape)
            else:
                part = np.concatenate([V[m:, c + m], V[m:, c - m]], axis=-1)
                new = family.step(table, both, part.reshape(-1, 2 * columns)).reshape(part.shape)
                out[m:, c + m], out[m:, c - m] = new[..., :columns], new[..., columns:]
        if self.sphere:                               # the places no state has
            for l in range(c):
                out[l, :c - l] = out[l, c + l + 1:] = 0.0
        return out

    def ground(self, V):
        return V[0, self.angular, 0] if self.sphere else V[self.angular, 0]


def _shared_runs(g):
    """``(starts, lengths)`` of the runs in which no column of ``g`` (steps, columns, axes) changes."""
    change = np.flatnonzero(np.any(g[1:] != g[:-1], axis=(1, 2))) + 1
    bounds = np.concatenate([[0], change, [len(g)]])
    return bounds[:-1], np.diff(bounds)


class _Plan:
    """How the columns ``g`` (steps, columns, axes) of one pore are played: the shared runs, and the tables their lengths need. ``peak`` is the
    largest phase (rad) of one step, ``units`` ``{steps: (parts, nodes)}``; ``work`` counts real multiply-adds, before anything is made."""

    def __init__(self, g, scale, dt, states, table_nodes):
        size = g[..., 0] if g.shape[2] == 1 else np.linalg.norm(g, axis=2)
        self.phase = size * scale * dt
        self.peak = float(np.abs(self.phase).max(initial=0.0))
        self.starts, self.lengths = _shared_runs(g)
        self.played = [int(n) for k, n in zip(self.starts, self.lengths, strict=True) if np.any(self.phase[k])]
        self.units, self.work = {}, 0.0
        if self.played:
            squares, cubes = sum(k ** 2 for k in states), sum(k ** 3 for k in states)

            def table(n, uses):
                """The cheapest way to play a run of ``n`` steps ``uses`` times: ``(work, parts, nodes)``. More parts make a smaller table
                and more products."""
                choices = []
                parts = max(1, ceil(n * self.peak / LONGEST_REACH))
                while True:
                    nodes = table_nodes(n * self.peak / parts)
                    made, played = 0.5 * nodes * EXPONENTIAL_IN_PRODUCTS * cubes, uses * parts * nodes * squares * g.shape[1]
                    choices.append((made + played, parts, nodes))
                    if played > made:
                        return min(choices)
                    parts *= 2

            def candidate(uses):
                found = {n: table(n, count) for n, count in uses.items()}
                return sum(w for w, _, _ in found.values()), {n: (parts, nodes) for n, (_, parts, nodes) in found.items()}
            # a table for every length, or one for their common divisor taken several times
            common = reduce(gcd, self.played)
            self.work, self.units = min(candidate(Counter(self.played)), candidate({common: sum(self.played) // common}), key=lambda c: c[0])


def family_sizes(shape, modes, turning):
    """How many states step together: one family for a fixed direction, two for a cylinder whose gradient turns, one an order ``m`` for a ball."""
    if shape == "plane":
        return [modes + 1]
    angular, radial = modes
    whole = (angular + 1) * radial
    if not turning:
        return [whole]
    if shape == "cylinder":
        return [whole, whole - radial]
    return [whole] + [(angular + 1 - m) * radial for m in range(1, angular + 1) for _ in range(2)]


def work(shape, modes, g, scale, dt, table_nodes):
    """The real multiply-adds :func:`echoes` would take for the columns ``g`` of one pore."""
    return _Plan(g, scale, dt, family_sizes(shape, modes, g.shape[2] > 1), table_nodes).work


def echoes(shape, modes, lam, B, rate, scale, g, dt, table_nodes):
    """The echo of every column of ``g`` (steps, columns, axes; T/m) in ONE pore, ``(columns,)``, real.

    One axis is a gradient of fixed direction; two (cylinder) or three (ball) are one that may turn. ``lam`` and ``B`` are the unit
    pore's one-axis basis (:func:`dmipy_analytic.restricted.matrix_method._unit_modes`), ``rate`` is ``D / a^2`` (1/s), ``scale`` ``gamma a``,
    ``table_nodes(reach)`` the nodes a table needs."""
    turning = g.shape[2] > 1
    plan = _Plan(g, scale, dt, family_sizes(shape, modes, turning), table_nodes)
    basis = (_Turning if turning else _OneAxis)(shape, modes, lam, B)
    V = basis.start(g.shape[1])
    if not plan.played:
        return basis.ground(V)
    if turning:
        size = np.linalg.norm(g, axis=2)
        safe = np.where(size > 0, size, 1.0)
        polar = np.arccos(np.clip(g[..., 2] / safe, -1.0, 1.0)) if g.shape[2] == 3 else np.zeros_like(size)
        direction = np.stack([polar, np.arctan2(g[..., 1], g[..., 0])], axis=1)          # (steps, 2, columns)
    tables = {n: [f.table(rate * n * dt / parts, n * plan.peak / parts, nodes) for f in basis.families]
              for n, (parts, nodes) in plan.units.items()}
    was = None
    for k, n in zip(plan.starts, plan.lengths, strict=True):
        if not np.any(plan.phase[k]):
            V = basis.decayed(V, rate * n * dt)
            continue
        if turning:
            now = direction[k] if was is None else np.where(size[k] > 0, direction[k], was)
            V = basis.turned(V, was, now)
            was = now
        unit = n if n in tables else next(iter(tables))
        parts, nodes = plan.units[unit]
        T = np.cos(np.arange(nodes)[:, None] * np.arccos(np.clip(plan.phase[k] / plan.peak, -1.0, 1.0)))
        for _ in range(parts * (n // unit)):
            V = basis.stepped(V, tables[unit], T)
    return basis.ground(V)
