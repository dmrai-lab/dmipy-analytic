r"""The Bloch-Torrey equation in a closed cylinder (uniform along its axis) or sphere with any number of concentric
layers, each with a diffusivity and a T2 of its own, between walls that let water through: solved in the modes of
the whole layered pore, to a stated accuracy, under any gradient waveform.

**The problem.** The layer ``j`` lies between the radii ``r_{j-1}`` and ``r_j``, with the diffusivity ``D_j`` and the
transverse relaxation time ``T2_j``. The transverse magnetisation density ``m`` obeys

    dm/dt = D_j lap m - m / T2_j - i gamma (g(t) . x) m,

and at the wall between two layers

    D_j m'(r_j-) = D_{j+1} m'(r_j+) = kappa_j (m(r_j+) - m(r_j-)),

the membrane condition of :mod:`~dmipy_analytic.permeable_shell`, which is the case of two layers. ``kappa_j = 0`` seals
the wall, ``kappa_j = inf`` removes it (the density is continuous). The outermost wall reflects. At equilibrium the
density is the same in every layer, also where the diffusivities differ.

**The method.** Without gradient and relaxation the pore has modes: Bessel functions in every layer (spherical ones for
the sphere) times the harmonics of the angle, joined at the walls. In these modes the diffusion is diagonal, the
gradient couples neighbouring harmonics, and T2 couples the modes of one harmonic (multilayered pores in this way:
Grebenkov 2010, J. Magn. Reson. 205:181). The rates are searched by matching and counted by a second route
(:mod:`~dmipy_analytic._nested_radial`), so a missed mode is refused (:class:`SpectralCountMismatch`) and never read
over. The largest rate and the highest harmonic are raised until the signal settles.

**The errors** are given with every signal, for each read time and each layer: :class:`NestedSignal`. The form needs
scipy (the ``special`` extra), imported inside it.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

from ._extras import need
from ._nested_radial import RadialBlock, SpectralCountMismatch, SpectralCountUnresolved
from .constants import GAMMA
from .permeable_shell import PermeableShell, _tridiagonal

__all__ = ["NestedWalls", "NestedSignal", "SpectralCountMismatch", "SpectralCountUnresolved",
           "ModalConvergenceError"]


class ModalConvergenceError(RuntimeError):
    """The read tolerance could not be resolved within the refinement budget."""


@dataclass(frozen=True)
class NestedSignal:
    """The signal of :meth:`NestedWalls.signal` as a share of the magnetisation at the start, with its errors.

    ``total`` has one complex value for each read time, ``layers`` one row for each read time and one column for each
    layer, inside out. ``degree`` is the highest harmonic, ``rate_cutoff`` (1/s) the largest rate and ``mode_count`` the
    number of modes used.

    The errors are absolute, one row for each read time, the total first and then the layers. ``modal_error`` is how
    far the signal moved over the last two refinements (measured, not a bound), ``quadrature_error`` and ``time_error``
    how far it moved with more nodes and with half the time step. ``initial_tail`` is a bound, apart from these: the part
    of a start that jumps from layer to layer which the modes used cannot hold. It matters only at the very first times,
    before that part has decayed.
    """

    total: np.ndarray
    layers: np.ndarray
    degree: int
    rate_cutoff: float
    mode_count: int
    modal_error: np.ndarray
    initial_tail: np.ndarray
    quadrature_error: np.ndarray
    time_error: np.ndarray


def _positive(value, name):
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be positive and finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be positive and finite") from error
    if not np.isfinite(number) or number <= 0.:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _gradient(value, cylinder, *, continuous=False):
    vector = np.asarray(value, dtype=float)
    if cylinder:
        if vector.shape == (3,):
            if vector[2] != 0. or continuous:
                raise ValueError("axial gradient unsupported for NestedWalls cylinder; use transverse components")
            vector = vector[:2]
        size = 2
    else:
        size = 3
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"waveform gradient must have {size} finite components")
    return vector


@dataclass(frozen=True)
class _Waveform:
    ends: np.ndarray
    vectors: np.ndarray
    function: Callable | None
    fixed_axis: bool
    encoded: bool

    @classmethod
    def parse(cls, waveform, times, cylinder):
        if callable(waveform):
            _gradient(waveform(0.), cylinder, continuous=True)
            return cls(np.array([]), np.empty((0, 0)), waveform, False, True)
        durations = []
        played = []
        for duration, vector in waveform:
            durations.append(_positive(duration, "waveform duration"))
            played.append(_gradient(vector, cylinder))
        ends = np.cumsum(durations)
        if not len(ends) or times[-1] > ends[-1] + 8 * np.spacing(ends[-1]):
            raise ValueError("waveform must cover every read time")
        vectors = np.array(played)
        magnitudes = np.linalg.norm(vectors, axis=1)
        if not magnitudes.any():
            return cls(ends, vectors, None, True, False)
        pivot = int(np.argmax(magnitudes))
        axis = vectors[pivot] / magnitudes[pivot]
        # Check collinearity to roundoff before using rotational symmetry.
        scalars = vectors @ axis
        fixed_axis = bool(np.all(np.linalg.norm(vectors - scalars[:, None] * axis, axis=1)
                                 <= 8 * np.finfo(float).eps * magnitudes))
        return cls(ends, scalars[:, None] if fixed_axis else vectors, None, fixed_axis, True)


def _upper_components(dimension, degree, order):
    """Matrix entries from (degree, order) to the next degree."""
    if dimension == 2:
        if order >= 0:
            yield order + 1, (0.5, -0.5j)
        if order <= 0:
            yield order - 1, (0.5, 0.5j)
        return
    denom = (2 * degree + 1) * (2 * degree + 3)
    plus = sqrt((degree + order + 1) * (degree + order + 2) / denom) / 2
    minus = sqrt((degree - order + 1) * (degree - order + 2) / denom) / 2
    z = sqrt(((degree + 1)**2 - order**2) / denom)
    yield order + 1, (-plus, 1j * plus, 0.)
    yield order - 1, (minus, 1j * minus, 0.)
    yield order, (0., 0., z)


@dataclass(frozen=True)
class _Degree:
    rates: np.ndarray
    values: np.ndarray
    masks: np.ndarray
    damping: np.ndarray


class NestedWalls:
    """A closed cylinder or sphere of concentric layers.

    Parameters
    ----------
    geometry : str
        ``"cylinder"`` (uniform along its axis; the gradient lies across it) or ``"sphere"``.
    layers : sequence of (float, float, float or None)
        Inside out, for each layer its outer radius (m), its diffusivity (m^2/s) and its T2 (s; ``None``: no relaxation).
    permeabilities : sequence of float
        The permeability (m/s) of the wall at each of these radii: zero seals it, ``inf`` takes it away. The last is the
        outer wall and has to be zero.
    """

    def __init__(self, geometry: str, layers: Sequence, permeabilities: Sequence):
        if geometry not in ("cylinder", "sphere"):
            raise ValueError("geometry must be cylinder or sphere")
        if layers is None or not len(layers):
            raise ValueError("provide at least one layer")
        if permeabilities is None:
            raise ValueError("wall 0: provide a permeability")
        if len(permeabilities) != len(layers):
            missing = min(len(permeabilities), len(layers))
            raise ValueError(f"wall {missing}: provide one permeability for each radius, including the exterior")
        radii = [0.]
        diffusion = []
        relaxation = []
        walls = []
        for j, layer in enumerate(layers):
            try:
                radius, diffusivity, t2 = layer
            except (TypeError, ValueError) as error:
                raise ValueError(f"layer {j} needs outer radius, D, and T2 (or None)") from error
            radii.append(_positive(radius, f"layer {j} radius"))
            if radii[-1] <= radii[-2]:
                raise ValueError(f"layer {j} radius must strictly increase")
            diffusion.append(_positive(diffusivity, f"layer {j} D"))
            relaxation.append(0. if t2 is None else 1. / _positive(t2, f"layer {j} T2"))
            try:
                wall = float(permeabilities[j])
            except (TypeError, ValueError) as error:
                raise ValueError(f"wall {j} permeability must be nonnegative") from error
            if np.isnan(wall) or wall < 0.:
                raise ValueError(f"wall {j} permeability must be nonnegative")
            walls.append(wall)
        if walls[-1] != 0.:
            raise ValueError(f"exterior wall {len(walls) - 1} permeability must be zero")
        self.geometry = geometry
        self.dimension = 2 if geometry == "cylinder" else 3
        self.radius = radii[-1]
        diffusivity_scale = min(diffusion)
        self.time_scale = self.radius**2 / diffusivity_scale
        self._edges = np.array(radii) / self.radius
        self._diffusion = np.array(diffusion) / diffusivity_scale
        self._relaxation = np.array(relaxation) * self.time_scale
        self._volumes = np.diff(self._edges**self.dimension) / self.dimension
        wall_flux = self._edges[1:]**(self.dimension - 1) * np.array(walls) * self.radius / diffusivity_scale
        self._blocks: list[tuple[int, RadialBlock]] = []
        lo = 0
        for hi, wall in enumerate(walls, start=1):
            if wall == 0.:
                self._blocks.append((lo, RadialBlock(self.dimension, tuple(self._edges[lo:hi + 1]),
                                                     tuple(self._diffusion[lo:hi]), tuple(wall_flux[lo:hi - 1]), lo)))
                lo = hi
        self._counts: dict[tuple[int, int, float], int] = {}
        self._spectra: dict[tuple[int, int], tuple[float, list[float]]] = {}

    def _count(self, block, degree, cutoff):
        key = (block.index, degree, cutoff)
        if key not in self._counts:
            self._counts[key] = block.count(degree, cutoff)
        return self._counts[key]

    def _cutoff(self, degree, target):
        for factor in (1., 1.00013, 1.00031, 1.00057):
            cutoff = target * factor
            try:
                for angular in range(degree + 1):
                    for _, block in self._blocks:
                        self._count(block, angular, cutoff)
            except SpectralCountUnresolved as error:
                failure = error
            else:
                return cutoff
        raise failure

    def _rates(self, degree, block, cutoff):
        key = (block.index, degree)
        expected = self._count(block, degree, cutoff)
        zero = int(degree == 0)
        if key in self._spectra:
            prior, rates = self._spectra[key]
            if prior >= cutoff:
                selected = [rate for rate in rates if rate < cutoff]
                if len(selected) != expected:
                    raise SpectralCountMismatch(
                        f"degree {degree}, block {block.index}, cutoff {cutoff:g}: counted {expected}, returned {len(selected)}"
                    )
                return selected
        else:
            rates = [0.] if zero else []
            turning_bound = min(block.diffusion) * degree * (degree + self.dimension - 2) / block.edges[-1]**2
            prior = min(cutoff / 4, max(turning_bound * 0.9, 1e-8))
            if expected > zero:
                for _ in range(8):
                    if self._count(block, degree, prior) == zero:
                        break
                    prior /= 10
                else:
                    raise SpectralCountUnresolved(
                        f"degree {degree}, block {block.index}, cutoff {prior:g}: cannot separate the positive spectrum from zero"
                    )
        finished = rates + block.roots(degree, prior, cutoff, len(rates), expected)
        self._spectra[key] = (cutoff, finished)
        return finished

    def _radial(self, degree, cutoff, nodes, weights):
        rates = []
        values = []
        for start, block in self._blocks:
            stop = start + len(block.diffusion)
            for rate in self._rates(degree, block, cutoff):
                profile = np.zeros_like(nodes)
                profile[start:stop] = block.matching(degree, rate, nodes[start:stop]) if rate else 1.
                profile /= np.sqrt(np.sum(profile**2 * weights))
                rates.append(rate)
                values.append(profile)
        radial = np.asarray(values).reshape(len(rates), *nodes.shape)
        masks = np.einsum("mjq,jq->mj", radial, weights)
        radial_flat = radial.reshape(len(rates), nodes.size)
        damping = (radial_flat * (weights * self._relaxation[:, None]).ravel()) @ radial_flat.T
        return _Degree(np.asarray(rates), radial_flat, masks, damping)

    def _operators(self, degree, cutoff, order, fixed_axis):
        sparse = need("scipy.sparse")
        edges = self._edges
        x, w = need("scipy.special").roots_legendre(order)
        half = np.diff(edges) / 2
        nodes = (edges[:-1] + half)[:, None] + half[:, None] * x
        weights = half[:, None] * w * nodes**(self.dimension - 1)
        radial = [self._radial(l, cutoff, nodes, weights) for l in range(degree + 1)]
        keys = [(l, m) for l, entry in enumerate(radial) if len(entry.rates)
                for m in ((0,) if fixed_axis else ((-l, l) if self.dimension == 2 and l else range(-l, l + 1)))]
        index = {key: i for i, key in enumerate(keys)}
        sizes = [len(radial[l].rates) for l, _ in keys]
        loss = sparse.block_diag([sparse.diags(radial[l].rates) + sparse.csr_matrix(radial[l].damping) for l, _ in keys],
                                 format="csr")
        rank = 1 if fixed_axis else self.dimension
        pieces = [{(i, i): sparse.csr_matrix((n, n), dtype=complex) for i, n in enumerate(sizes)} for _ in range(rank)]
        radial_edges = [(upper.values * (weights * nodes).ravel()) @ lower.values.T
                        for lower, upper in zip(radial, radial[1:])]
        _, parallel, _ = _tridiagonal(self.geometry, degree + 1)
        for column, (l, m) in enumerate(keys):
            if l == degree:
                continue
            couplings = ((0, (parallel[l + 1, l],)),) if fixed_axis else _upper_components(self.dimension, l, m)
            for upper_m, coefficients in couplings:
                if (l + 1, upper_m) not in index:
                    continue
                row = index[l + 1, upper_m]
                for matrix, coefficient in zip(pieces, coefficients):
                    if coefficient:
                        entry = sparse.csr_matrix(coefficient * radial_edges[l])
                        matrix[row, column] = entry
                        matrix[column, row] = entry.conjugate().T
        positions = [sparse.bmat([[part.get((i, j)) for j in range(len(keys))] for i in range(len(keys))], format="csr")
                     for part in pieces] if degree else []
        masks = np.pad(radial[0].masks.T, ((0, 0), (0, sum(sizes) - sizes[0])))
        return loss, positions, masks

    def _read(self, waveform, times, weights, degree, cutoff, order, precision, *, split=False):
        expm = need("scipy.linalg").expm
        expm_multiply = need("scipy.sparse.linalg").expm_multiply
        loss, positions, masks = self._operators(degree, cutoff, order, waveform.fixed_axis)
        m0 = self._volumes @ weights
        initial = weights @ masks
        tail = sqrt(max(0., float(self._volumes @ weights**2 - initial @ initial)))
        tail_by_mask = tail * np.sqrt(np.r_[self._volumes.sum(), self._volumes]) / m0
        state = initial.astype(complex)
        current = 0.
        segment = 0
        reads = []
        scaled_positions = [(-1j * GAMMA * self.radius * self.time_scale) * pos for pos in positions]

        def generator(vector):
            return sum((g * pos for g, pos in zip(vector, scaled_positions) if g), -loss)

        function = waveform.function
        if function is None:
            generators = [generator(vector) for vector in waveform.vectors]
        else:
            def derivative(t, y):
                vector = _gradient(function(t), self.dimension == 2, continuous=True)
                return (generator(vector) @ y) / self.time_scale

        for time in times:
            if function is not None and time > current:
                step = (time - current) / 2 if split else np.inf
                sol = need("scipy.integrate").solve_ivp(derivative, (current, time), state, method="DOP853",
                                rtol=precision, atol=precision * np.linalg.norm(initial) / len(initial), max_step=step)
                if not sol.success:
                    raise ModalConvergenceError(f"time integration failed at read {time:g}: {sol.message}")
                state = sol.y[:, -1]
            elif function is None:
                while current < time and segment < len(generators):
                    end = min(waveform.ends[segment], time)
                    dt = (end - current) / self.time_scale
                    steps = 2 if split else 1
                    operator = generators[segment] * (dt / steps)
                    if len(state) <= 192:
                        propagator = expm(operator.toarray())
                        for _ in range(steps):
                            if waveform.vectors[segment].any():
                                state = propagator @ state
                            else:
                                state = PermeableShell._apply(propagator, state[..., None])[..., 0]
                    else:
                        for _ in range(steps):
                            state = expm_multiply(operator, state)
                    current = end
                    if end == waveform.ends[segment]:
                        segment += 1
            current = time
            layer = masks @ state / m0 if time else self._volumes * weights / m0
            reads.append(np.r_[layer.sum(), layer])
        return np.asarray(reads), tail_by_mask, len(state)

    def signal(self, waveform, read_times, initial_weights, *, tolerance) -> NestedSignal:
        """The signal of all water and of the water in each layer at the given times.

        Parameters
        ----------
        waveform : sequence of (float, array_like) or callable
            Steps of ``(duration in s, gradient in T/m)``, or a continuous function of the time in s that gives the
            gradient. The effective gradient: the sign after a refocusing pulse folded in. Two components across the
            axis for the cylinder (a third is taken if it is zero), three for the sphere.
        read_times : array_like
            Increasing times in s.
        initial_weights : array_like
            The density of magnetisation in each layer at the start: equal numbers are water everywhere, one and zeros
            the water that starts in one layer.
        tolerance : float
            The sum of the measured errors is at most this at every read, else :class:`ModalConvergenceError`.
        """
        tolerance = _positive(tolerance, "tolerance")
        times = np.asarray(read_times, float)
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or times[0] < 0. or np.any(np.diff(times) <= 0.)):
            raise ValueError("read_times must be finite, nonnegative and strictly increasing")
        weights = np.asarray(initial_weights, float)
        if weights.shape != self._volumes.shape:
            raise ValueError("provide one initial weight per layer")
        for j, weight in enumerate(weights):
            if not np.isfinite(weight) or weight < 0.:
                raise ValueError(f"layer {j} initial weight must be nonnegative and finite")
        if not weights.any():
            raise ValueError("at least one layer initial weight must be positive")
        weights = weights / weights.max()
        program = _Waveform.parse(waveform, times, self.dimension == 2)
        degree = 4 if program.encoded else 0
        target = 64.
        cutoff = self._cutoff(degree, target)
        precision = max(3e-14, min(1e-9, tolerance / 100))
        order = self._order(cutoff)
        previous, _, _ = self._read(program, times, weights, degree, cutoff, order, precision)
        last_change = None
        for _ in range(8):
            target *= 2.
            next_degree = degree + 2 if program.encoded else 0
            cutoff = self._cutoff(next_degree, target)
            order = self._order(cutoff)
            radial, _, _ = self._read(program, times, weights, degree, cutoff, order, precision)
            current = radial
            if program.encoded:
                current, _, _ = self._read(program, times, weights, next_degree, cutoff, order, precision)
            change = np.maximum(abs(radial - previous), abs(current - radial))
            degree = next_degree
            if last_change is not None:
                modal = np.maximum(last_change, change)
                if np.max(modal) <= tolerance * 0.8:
                    quadrature, _, _ = self._read(program, times, weights, degree, cutoff, order + 8, precision)
                    values, tail, count = self._read(program, times, weights, degree, cutoff, order + 8,
                                                     precision / 8, split=True)
                    quadrature_error = abs(quadrature - current)
                    time_error = abs(values - quadrature)
                    if np.max(modal + quadrature_error + time_error) <= tolerance:
                        return NestedSignal(values[:, 0], values[:, 1:], degree, cutoff / self.time_scale, count,
                                            modal, np.broadcast_to(tail, values.shape).copy(),
                                            quadrature_error, time_error)
            last_change = change
            previous = current
        raise ModalConvergenceError(
            f"read tolerance {tolerance:g} unresolved at degree {degree}, rate cutoff {cutoff / self.time_scale:g} s^-1"
        )

    def _order(self, cutoff):
        phase = np.diff(self._edges) * np.sqrt(cutoff / self._diffusion)
        return max(24, ceil(float(np.max(phase))) + 16)
