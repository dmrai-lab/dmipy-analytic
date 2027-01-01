"""The one-dimensional Bloch-Torrey equation on an interval of layers, solved to a stated accuracy: the semi-closed
reference for the situations in which restriction, exchange through membranes, relaxation (in the bulk and at the
walls), off-resonance and a background field gradient act together.

**The equation.** The transverse magnetisation density ``m(x, t)`` on ``[x_0, x_N]`` obeys

    dm/dt = D m'' - [R2(x) + i omega(x) + i gamma (G(t) + g0) x] m,

with one diffusivity ``D``, the bulk relaxation rate ``R2(x)`` and the off-resonance ``omega(x)`` constant on each layer,
the applied gradient ``G(t)`` along ``x`` and a background (static) field gradient ``g0`` along ``x``. The interval is
divided into layers by interior edges; at each interior edge the flux ``J = -D m'`` obeys the membrane conditions

    J(x_e-) = kappa (m_- - m_+) + rho_e m_-,      J(x_e+) = kappa (m_- - m_+) - rho_e m_+,

the transmission condition ``D m' = kappa [m]`` with a permeability ``kappa`` (Tanner JE (1978), J. Chem. Phys. 69:1748) and a
surface relaxivity ``rho_e`` on each face of the membrane. The permeabilities may change in time, piecewise constant: at
each of a list of breakpoints every edge takes a new ``kappa``. An edge of infinite permeability and no relaxivity is no
membrane at all: the layers on either side differ in their ``R2`` and ``omega`` only. The two ends are walls with
the Robin condition ``D m' = +rho m`` at the left wall and ``D m' = -rho m`` at the right one (Brownstein KS, Tarr CE (1979), Phys. Rev. A 19:2446):
``rho = 0`` is a reflecting wall. An ideal 180-degree pulse conjugates the magnetisation, ``m -> conj(m)``; the
gradient is the one played (its sign is not folded in), and so is the background, which does not switch off.

**Bound pools on the faces.** A membrane may carry, on each of its two faces, a pool of spins bound to the surface (the
macromolecular pool of magnetization transfer, or any surface-adsorbed state). The free water at a face binds at the
reactivity ``k_on`` (m/s: the binding flux per unit free density at the face) and each bound spin returns to the same
face after an exponential dwell of mean ``tau_b``; a bound spin does not diffuse, relaxes at ``R2b`` and precesses at
``omega_b`` plus the field at the face. On the face ``-`` of an edge at ``x_e`` (the ``+`` face is the mirror):

    J(x_e-) = kappa (m_- - m_+) + rho_e m_- + k_on m_- - b_- / tau_b,
    db_-/dt = k_on m_- - b_- / tau_b - [R2b + i omega_b + i gamma (G(t) + g0) x_e] b_-,

with ``b_-`` the bound magnetisation per unit area of the face. Without relaxation the bound pool of a face holds
``k_on tau_b`` times the free density at the face at equilibrium. These are the Bloch-McConnell equations of a free
and a bound pool, with the exchange local to the faces and the free pool's diffusion resolved.

**The method.** Cell-centred finite volumes: each layer is divided into cells of (nearly) equal width, the flux across
a face between two cells is the conductance of the two half-cells in series, and across a membrane or at a wall the
face's nodes are eliminated from the resistor network of the half-cells, the permeability and the relaxivities (a
symmetric Schur complement). The diffusion operator ``-H^-1 C`` (``H`` the cell widths, ``C`` the symmetric
conductance matrix) is symmetrised, ``-H^-1/2 C H^-1/2 = U diag(lambda) U^T`` with ``lambda <= 0``, and each step of
``dt`` is the Strang split: half a step of diffusion in that eigenbasis, the potential ``R2 + i omega + i gamma G x``
applied exactly (it is diagonal), half a step of diffusion. A face with a bound pool joins its pool to the face node of
the network (the conductance ``k_on`` to the pool, the release ``b / tau_b`` back into the node); the pools are states
of their own, the exchange is reversible, and the operator on the cells and the pools is symmetrised by the
equilibrium masses (a cell's width, a pool's ``k_on tau_b``), so the same eigenbasis and split carry it. A permeability that changes at a breakpoint changes the
operator there: the state, continuous in time, is carried from one interval's eigenbasis into the next's
(``c' = U'^T U c``) at the start of the first step after the breakpoint, which lies on a step boundary, so the restart
is exact.

**Exact steps.** Without a stated number of sub-steps nothing is split: on the slowest modes of the same operator a run of equal
gradient is one matrix exponential (:mod:`dmipy_analytic._modal_steps`), shared by every strength and every waveform of the call, and
modes are added until the answer stands still.

**Its accuracy.** The scheme is second order in the cell width: refining it by two leaves a quarter of the error, so the change is three
quarters of it. The same holds of the step where the sub-steps are stated. The cell count and the sub-steps are arguments, and the
tests state the error of the defaults by refining both (Richardson), on every configuration they compare.

It needs numpy alone.
"""
import math

import numpy as np

from . import _modal_steps
from ._strang import LOSS_TOL, MAX_PARTS, check_parts, halved, keep_water, parts_needed
from .constants import GAMMA

__all__ = ["BlochTorrey1D"]

MODES_TOL = 1e-3 * LOSS_TOL
"""The error of a signal, of its loss, at which the modes of the exact steps suffice: far below what the cells leave, which a caller
measures by refining them."""
SMALL_GRID = 240
"""Up to this many cells all modes are taken where the slowest do not suffice."""
ROUNDING = 1e-13
"""The change of a signal below which it stands still whatever its loss."""
EXTINCT = 45.0
"""A mode that decays by ``exp(-45) = 3e-20`` within half a step is not carried."""
WAVES_PER_LENGTH = 4.0
"""The shortest wave to begin with, in turned lengths ``(D / gamma G)^(1/3)``."""


def _per_layer(value, n_layers, name):
    """``value`` as a float array of one entry per layer: a scalar repeated, or a sequence of ``n_layers``."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_layers, float(arr))
    if arr.shape != (n_layers,):
        raise ValueError(f"{name} is a scalar or one value per layer ({n_layers}), not an array of shape {arr.shape}")
    return arr.copy()


def _per_edge(value, n_edges, name):
    """``value`` as a float array of one entry per interior edge (scalar repeated, or ``n_edges`` values)."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_edges, float(arr))
    if arr.shape != (n_edges,):
        raise ValueError(f"{name} is a scalar or one value per interior edge ({n_edges}), not an array of shape "
                         f"{arr.shape}")
    return arr.copy()


def _membrane_block(g_left, g_right, kappa, rho):
    """The 2x2 symmetric conductance block of a membrane between two half-cells: the face nodes ``m_-`` and ``m_+``
    eliminated from the network ``node_L -g_left- m_- -kappa- m_+ -g_right- node_R`` with ``rho`` from each face node to
    ground. ``Y = diag(g) - diag(g) M^-1 diag(g)``, ``M = [[g_left + kappa + rho, -kappa], [-kappa, g_right + kappa +
    rho]]``; ``h dm/dt = -Y m`` on the two cells."""
    g = np.array([g_left, g_right])
    M = np.array([[g_left + kappa + rho, -kappa], [-kappa, g_right + kappa + rho]])
    Y = np.diag(g) - (g[:, None] * np.linalg.solve(M, np.diag(g)))
    return 0.5 * (Y + Y.T)


class BlochTorrey1D:
    """The 1-D Bloch-Torrey equation on layers between two walls:
    ``BlochTorrey1D(edges_m, D, permeability=..., R2=..., omega=...).signal(G, dt, refocus=...)``.

    Parameters
    ----------
    edges_m : sequence of float
        The layers' edges in increasing order, m: the first and the last are the walls, every other one an interior
        edge (a membrane, or a change of ``R2`` / ``omega`` alone). The coordinate ``x`` of the gradient terms is this
        one, so the origin is where the caller puts it (it sets the phase of an unbalanced waveform, not its magnitude).
    diffusivity : float
        The diffusivity ``D``, m^2/s, the same in every layer.
    permeability : float or sequence of float, or a sequence of them
        The permeability ``kappa`` of each interior edge, m/s: ``0`` seals it, ``numpy.inf`` makes it no membrane.
        With ``permeability_breakpoints``, one such entry per interval of time (the first from the excitation to the
        first breakpoint, the last from the last breakpoint on).
    permeability_breakpoints : sequence of float
        The times (s after the excitation, positive and strictly increasing) at which every edge's permeability takes
        its next value. Empty: the permeability is constant.
    membrane_relaxivity : float or sequence of float
        The surface relaxivity ``rho_e`` on each face of each interior edge, m/s (an edge with relaxivity needs a finite
        ``kappa``).
    wall_relaxivity : float or pair of float
        The surface relaxivity ``rho`` of the left and the right wall, m/s (``0``: reflecting).
    R2 : float or sequence of float
        The bulk relaxation rate of each layer, 1/s.
    omega : float or sequence of float
        The off-resonance angular frequency of each layer, rad/s.
    background_gradient : float
        A static field gradient ``g0`` along ``x``, T/m: the off-resonance ``gamma g0 x`` added to ``omega``.
    density : float or sequence of float
        The magnetisation density of each layer at the excitation (the spins' density): ``(1, 0)`` starts every
        spin in the first of two layers. The signal is normalised to the total at the excitation.
    binding_reactivity : float or sequence of float
        The reactivity ``k_on`` of the bound pool on each face of each interior edge, m/s (``0``: no bound pool; an
        edge with one is a membrane of finite permeability).
    dwell_time : float or sequence of float
        The mean dwell ``tau_b`` of a bound spin on each edge's faces, s (positive and finite where ``k_on > 0``).
    bound_R2, bound_omega : float or sequence of float
        The bound pools' transverse relaxation rate (1/s) and off-resonance (rad/s) on each edge's faces.
    bound_start : {"equilibrium", "empty"}
        The bound pools at the excitation: each face's pool at equilibrium with its layer's ``density`` (``k_on tau_b``
        times it, excited with the free water), or empty.
    n_cells : int
        The number of cells across the whole interval, shared among the layers in proportion to their widths (at
        least two per layer).
    gamma : float
        The gyromagnetic ratio, rad/(s T).

    Attributes
    ----------
    permeability : ndarray, shape (n_intervals, n_edges)
        The permeability of each interior edge on each interval of time.
    permeability_breakpoints : ndarray, shape (n_intervals - 1,)
        The times at which the intervals change, s.
    lam, U : ndarray
        The eigenvalues and eigenvectors of the symmetrised diffusion operator on each interval, on the cells and then
        the bound pools: shapes ``(n_intervals, n_states)`` and ``(n_intervals, n_states, n_states)``.
    n_pools : int
        The bound pools (two per edge with ``k_on > 0``: its ``-`` face, then its ``+`` face), after the cells.
    x_state, R2_state, omega_state, sqrt_w, mass0 : ndarray, shape (n_states,)
        Per state (the cells, then the pools): the position, the relaxation rate, the off-resonance (the background
        included), the square root of its equilibrium mass (the symmetrisation) and its magnetisation at the
        excitation (a cell's density times its width; a pool's per unit area).
    """

    def __init__(self, edges_m, diffusivity, *, permeability=np.inf, permeability_breakpoints=(), membrane_relaxivity=0.0,
                 wall_relaxivity=0.0, R2=0.0, omega=0.0, background_gradient=0.0, density=1.0, binding_reactivity=0.0,
                 dwell_time=np.inf, bound_R2=0.0, bound_omega=0.0, bound_start="equilibrium", n_cells=800, gamma=GAMMA):
        edges = np.asarray(edges_m, dtype=np.float64)
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise ValueError(f"edges_m is two or more finite, strictly increasing positions in metres, not {edges_m!r}")
        D = float(diffusivity)
        if not np.isfinite(D) or D <= 0:
            raise ValueError(f"the diffusivity is a positive number in m^2/s, not {diffusivity!r}")
        n_layers = len(edges) - 1
        n_edges = n_layers - 1
        breaks = np.asarray(permeability_breakpoints, dtype=np.float64)
        if breaks.ndim != 1 or not np.all(np.isfinite(breaks)) or np.any(breaks <= 0) or np.any(np.diff(breaks) <= 0):
            raise ValueError(f"permeability_breakpoints are positive, strictly increasing times in seconds, not "
                             f"{permeability_breakpoints!r}")
        if breaks.size:
            if isinstance(permeability, (str, bytes)) or not hasattr(permeability, "__len__") \
                    or len(permeability) != breaks.size + 1:
                raise ValueError(f"with {breaks.size} permeability_breakpoints the permeability is a sequence of "
                                 f"{breaks.size + 1} entries, one per interval of time, not {permeability!r}")
            kappa = np.stack([_per_edge(k, n_edges, f"permeability[{j}]") for j, k in enumerate(permeability)])
        else:
            kappa = _per_edge(permeability, n_edges, "permeability")[None]
        rho_e = _per_edge(membrane_relaxivity, n_edges, "membrane_relaxivity")
        rho_w = np.asarray(wall_relaxivity, dtype=np.float64)
        rho_w = np.full(2, float(rho_w)) if rho_w.ndim == 0 else rho_w
        if rho_w.shape != (2,):
            raise ValueError(f"wall_relaxivity is one value or the pair (left, right), not {wall_relaxivity!r}")
        if np.any(kappa < 0) or np.any(np.isnan(kappa)):
            raise ValueError(f"a permeability is non-negative (numpy.inf: no membrane), not {permeability!r}")
        if np.any(rho_e < 0) or not np.all(np.isfinite(rho_e)) or np.any(rho_w < 0) or not np.all(np.isfinite(rho_w)):
            raise ValueError("a surface relaxivity is a finite non-negative number in m/s")
        if np.any(np.isinf(kappa) & (rho_e[None] > 0)):
            raise ValueError("a membrane with a surface relaxivity has a finite permeability; an edge of infinite "
                             "permeability is no membrane and has no faces to relax on")
        k_on = _per_edge(binding_reactivity, n_edges, "binding_reactivity")
        tau_b = _per_edge(dwell_time, n_edges, "dwell_time")
        R2b = _per_edge(bound_R2, n_edges, "bound_R2")
        omb = _per_edge(bound_omega, n_edges, "bound_omega")
        if np.any(k_on < 0) or not np.all(np.isfinite(k_on)):
            raise ValueError("a binding reactivity is a finite non-negative number in m/s")
        bind = k_on > 0
        if np.any(bind & ~((tau_b > 0) & np.isfinite(tau_b))):
            raise ValueError("an edge with a bound pool has a positive, finite dwell_time")
        if np.any(np.isinf(kappa) & bind[None]):
            raise ValueError("a bound pool lies on the faces of a membrane of finite permeability; an edge of infinite "
                             "permeability is no membrane and has no faces to bind to")
        if np.any(R2b[bind] < 0) or not np.all(np.isfinite(R2b)) or not np.all(np.isfinite(omb)):
            raise ValueError("a bound pool's R2 is finite and non-negative, its omega finite")
        if bound_start not in ("equilibrium", "empty"):
            raise ValueError(f"bound_start is 'equilibrium' or 'empty', not {bound_start!r}")
        n_cells = int(n_cells)
        width = np.diff(edges)
        per_layer = np.maximum(2, np.round(n_cells * width / width.sum()).astype(int))

        self.edges, self.D, self.gamma = edges, D, float(gamma)
        self.permeability, self.membrane_relaxivity, self.wall_relaxivity = kappa, rho_e, rho_w
        self.permeability_breakpoints = breaks
        self.background_gradient = float(background_gradient)
        self.n_layers = n_layers
        self.cells_per_layer = per_layer
        self.R2_layers = _per_layer(R2, n_layers, "R2")
        self.omega_layers = _per_layer(omega, n_layers, "omega")
        density = _per_layer(density, n_layers, "density")
        if np.any(density < 0) or not np.any(density > 0):
            raise ValueError("the density is non-negative in every layer and positive in one")

        layer = np.repeat(np.arange(n_layers), per_layer)
        h = np.repeat(width / per_layer, per_layer)
        x = np.concatenate([edges[i] + (np.arange(n) + 0.5) * width[i] / n for i, n in enumerate(per_layer)])
        n = len(h)
        self.layer, self.h, self.x = layer, h, x

        g_half = 2.0 * D / h                                           # the conductance of a half-cell
        s = 1.0 / np.sqrt(h)
        pool_edge = np.repeat(np.nonzero(bind)[0], 2)                  # the pools: (edge, face -), (edge, face +)
        n_pools = len(pool_edge)
        first_pool = {int(e): n + 2 * i for i, e in enumerate(np.nonzero(bind)[0])}

        def operator(k):
            """The eigendecomposition of the symmetrised operator (diffusion, membranes, binding) at the edges'
            permeabilities ``k``, on the cells and the pools."""
            A = np.zeros((n + n_pools, n + n_pools))
            for i in range(n - 1):
                e = layer[i]                                           # across a layer's edge: the edge e
                if layer[i + 1] != e and np.isfinite(k[e]):
                    if bind[e]:
                        # the face nodes eliminated with their pools: M f = G m + b / tau_b
                        gi, gj = g_half[i], g_half[i + 1]
                        G = np.diag([gi, gj])
                        M = np.array([[gi + k[e] + rho_e[e] + k_on[e], -k[e]], [-k[e], gj + k[e] + rho_e[e] + k_on[e]]])
                        Mi = np.linalg.inv(M)
                        sc = np.diag(s[i:i + 2])
                        r = math.sqrt(k_on[e] / tau_b[e])
                        cc, ff = slice(i, i + 2), slice(first_pool[int(e)], first_pool[int(e)] + 2)
                        A[cc, cc] += sc @ (G @ Mi @ G - G) @ sc
                        A[cc, ff] += r * (sc @ G @ Mi)
                        A[ff, cc] += r * (Mi @ G @ sc)
                        A[ff, ff] += (k_on[e] / tau_b[e]) * Mi - np.eye(2) / tau_b[e]
                        continue
                    Y = _membrane_block(g_half[i], g_half[i + 1], k[e], rho_e[e])
                else:                                                  # two half-cells in series
                    Y = np.array([[1.0, -1.0], [-1.0, 1.0]]) / (1.0 / g_half[i] + 1.0 / g_half[i + 1])
                A[i:i + 2, i:i + 2] -= s[i:i + 2, None] * Y * s[None, i:i + 2]
            for cell, rho in ((0, rho_w[0]), (n - 1, rho_w[1])):      # the Robin walls: half-cell and rho in series
                if rho > 0:
                    A[cell, cell] -= s[cell] ** 2 * g_half[cell] * rho / (g_half[cell] + rho)
            lam, U = np.linalg.eigh(0.5 * (A + A.T))                   # A = U diag(lam) U^T, lam <= 0
            if not np.any(rho_e) and not np.any(rho_w):
                closed = np.r_[0, np.cumsum(k == 0)]                   # the closed compartment of each layer
                side = pool_edge + np.tile([0, 1], n_pools // 2)
                lam, U = keep_water(lam[::-1], U[:, ::-1], np.r_[np.sqrt(h), np.sqrt(k_on[pool_edge] * tau_b[pool_edge])],
                                    np.r_[closed[layer], closed[side]])
                lam, U = lam[::-1], U[:, ::-1]
            return lam, U

        ops = [operator(k) for k in kappa]
        self.lam = np.stack([lam for lam, _ in ops])
        self.U = np.stack([U for _, U in ops])
        self.m0 = density[layer]
        self.R2_cells = self.R2_layers[layer]
        self.omega_cells = self.omega_layers[layer] + self.gamma * self.background_gradient * x
        # the states: the cells, then the pools (each at its edge, on the side of its face)
        self.binding_reactivity, self.dwell_time, self.bound_R2, self.bound_omega = k_on, tau_b, R2b, omb
        self.n_pools = n_pools
        self.pool_edge = pool_edge
        self.pool_side = pool_edge + np.tile([0, 1], n_pools // 2)       #: the layer each pool's face belongs to
        xe = edges[1:-1][pool_edge]
        self.x_state = np.concatenate([x, xe])
        self.R2_state = np.concatenate([self.R2_cells, R2b[pool_edge]])
        self.omega_state = np.concatenate([self.omega_cells, omb[pool_edge] + self.gamma * self.background_gradient * xe])
        self.sqrt_w = np.concatenate([np.sqrt(h), np.sqrt(k_on[pool_edge] * tau_b[pool_edge])])
        b0 = (k_on[pool_edge] * tau_b[pool_edge] * density[self.pool_side] if bound_start == "equilibrium"
              else np.zeros(n_pools))
        self.mass0 = np.concatenate([h * self.m0, b0])
        self.free = np.r_[np.ones(n, bool), np.zeros(n_pools, bool)]

    def signal(self, G, dt, *, refocus=(), sub_steps="auto", by_layer=False, pool="total"):
        """The complex signal after the gradient ``G`` played for ``len(G)`` steps of ``dt``.

        Parameters
        ----------
        G : array_like, shape (n_t,) or (n_meas, n_t)
            The physical gradient along ``x`` on each step (T/m), held constant over the step.
        dt : float
            The step, s.
        refocus : sequence of int
            The step indices before which an ideal 180 conjugates the magnetisation, strictly increasing in
            ``[0, n_t]`` (``n_t``: after the last step).
        sub_steps : int or "auto"
            ``"auto"`` plays each run of equal gradient as one exact step, in as many modes of the diffusion as the loss needs to stand
            still to 1e-6 of itself; what is left is the error of the cells. Where that takes too many modes, each step is divided into
            Strang steps, doubled until the loss stands still to 1e-3 of itself and refused (``step_too_long``) beyond 4096. A
            number divides each step into that many Strang steps, played as stated,
            unless the loss is forecast more than 1 per cent off (water that crosses a layer within a step): refused,
            with the number it takes. Every
            permeability breakpoint lies on a boundary of these steps, ``t = j dt / sub_steps`` for an integer ``j``
            (to a relative ``1e-9``); one that does not is refused.
        by_layer : bool
            Return the signal of each layer (the magnetisation summed over its cells, and over the pools on its faces)
            on a last axis instead of the total.
        pool : {"total", "free", "bound"}
            The magnetisation read: the free water and the bound pools together, or one of them.

        Returns
        -------
        complex or ndarray
            The magnetisation at the end (summed over the interval, or per layer), as a fraction of the total at the
            excitation (bound pools included); shape ``()`` or ``(n_meas,)`` (with ``(n_layers,)`` appended when
            ``by_layer``).
        """
        if pool not in ("total", "free", "bound"):
            raise ValueError(f"pool is 'total', 'free' or 'bound', not {pool!r}")
        G = np.asarray(G, dtype=np.float64)
        single = G.ndim == 1
        G2 = G[None] if single else G
        if G2.ndim != 2:
            raise ValueError(f"G is (n_t,) or (n_meas, n_t), not an array of shape {G.shape}")
        n_t = G2.shape[1]
        flips = [int(k) for k in refocus]
        if any(k != r for k, r in zip(flips, refocus)) or any(k < 0 or k > n_t for k in flips) \
                or any(b <= a for a, b in zip(flips, flips[1:])):
            raise ValueError(f"refocus holds strictly increasing step indices in [0, {n_t}], not {tuple(refocus)!r}")
        flips = set(flips)
        m = self._exact(G2, float(dt), flips) if isinstance(sub_steps, str) and sub_steps == "auto" else None
        if m is None:
            m, sub = self._settled(G2, float(dt), flips, sub_steps)
        if m is None:
            m = self._play(G2, float(dt), flips, sub)
        norm = float(np.sum(self.mass0))
        keep = np.ones(len(m), bool) if pool == "total" else (self.free if pool == "free" else ~self.free)
        m = np.where(keep[:, None], m, 0.0)
        if by_layer:
            lay = np.concatenate([self.layer, self.pool_side])
            out = np.stack([m[lay == i].sum(0) for i in range(self.n_layers)], axis=-1) / norm
        else:
            out = m.sum(0) / norm
        return out[0] if single else out

    def _fields(self, G2, flips):
        """Per interval of the permeability: the modes' rates and the fields' projection on them, for :mod:`._strang`."""
        sign = np.cumprod([-1.0 if k in flips else 1.0 for k in range(G2.shape[1])])
        weight = self.sqrt_w / np.sqrt(np.sum(self.sqrt_w ** 2))
        x, omega = (v - np.sum(weight ** 2 * v) for v in (self.x_state, self.omega_state))
        for lam, U in zip(self.lam, self.U):
            place, still = U.T @ (weight * x), U.T @ (weight * omega)
            yield -lam, (self.gamma * place[:, None, None] * G2[None] + still[:, None, None]) * sign

    def settled_parts(self, G, dt, *, refocus=()):
        """Into how many equal parts ``sub_steps="auto"`` splits a step of the waveform ``G``, shape ``(n_t,)``: the number to state
        for a traced waveform like it in the JAX twin."""
        G = np.asarray(G, dtype=np.float64)
        if G.ndim != 1:
            raise ValueError(f"G is one waveform (n_t,), not an array of shape {G.shape}")
        return self._settled(G[None], float(dt), {int(k) for k in refocus}, "auto")[1]

    def _settled(self, G2, dt, flips, sub_steps):
        """``(magnetisation, parts)`` for ``sub_steps`` as :meth:`signal` takes it: a number held to the forecast (the
        magnetisation then None, nothing was played), or ``"auto"`` halved until the loss stands still."""
        if isinstance(sub_steps, str):
            if sub_steps != "auto":
                raise ValueError(f"sub_steps is a positive integer or 'auto', not {sub_steps!r}")
            self.breakpoint_steps(dt)
            return self._halved(G2, dt, flips)
        sub = int(sub_steps)
        if sub < 1:
            raise ValueError(f"sub_steps is a positive integer, not {sub_steps!r}")
        for lam, field in self._fields(G2, flips):
            check_parts(lam, field, dt, sub, "sub_steps")
        return None, sub

    def _exact(self, G2, dt, flips):
        """The magnetisation by exact steps in the slowest modes (:mod:`._modal_steps`), more of them until every
        signal stands still, or all of a small grid's; None where that takes more than a third of a large one's, or nothing acts
        on the modes."""
        changes = self.breakpoint_steps(dt)
        rates = self.R2_state + 1j * self.omega_state
        if not np.any(G2) and np.ptp(rates) == 0.0:
            return None
        weight, norm = self.sqrt_w, float(np.sum(self.mass0))

        def run(modes, G):
            m = _modal_steps.play(list(zip(self.lam, self.U, strict=True)), self.x_state, rates, self.mass0 / weight, G, dt, self.gamma,
                                  flips=flips, changes=changes, modes=modes) * weight[:, None]
            return m, m.sum(0) / norm

        most = len(weight) if len(weight) <= SMALL_GRID else len(weight) // 3
        modes = self._first_modes(G2)
        if 3 * modes > 2 * most:
            return run(most, G2)[0] if most == len(weight) else None
        still = np.abs(run(modes, np.zeros((1, G2.shape[1])))[1])
        before = run(modes, G2)[1]
        while (modes := modes * 3 // 2) < most:
            m, now = run(modes, G2)
            allowed = np.maximum(MODES_TOL * np.abs(still - np.abs(now)), ROUNDING)
            if np.all(np.abs(now - before) <= 4.0 * allowed):             # half as many modes again leave about an eighth of the error
                return m
            before = now
        return run(most, G2)[0] if most == len(weight) else None

    def _first_modes(self, G2):
        """How many modes to begin with: waves down to a few times the length on which the strongest gradient turns the water."""
        length = float(self.edges[-1] - self.edges[0])
        turned = self.gamma * float(np.abs(G2).max(initial=0.0)) / self.D
        return max(24, int(np.ceil(WAVES_PER_LENGTH * length * turned ** (1.0 / 3.0) / np.pi)))

    def _halved(self, G2, dt, flips):
        """The magnetisation with the parts doubled until the loss stands still, and the parts."""
        fields = list(self._fields(G2, flips))
        even = np.ptp(self.R2_state) == 0.0
        if even and np.ptp(self.omega_state) == 0.0 and not np.any(G2):
            return self._play(G2, dt, flips, 1), 1                                             # nothing to split: every step is exact
        parts = max(parts_needed(lam, field, dt) for lam, field in fields)
        norm = float(np.sum(self.mass0))

        def run(m, still=False):
            state = self._play(G2, dt, flips, m, still=still)
            return state, state.sum(0) / norm

        quiet = run(1 if even else min(parts, MAX_PARTS), still=True)[1]
        return halved(run, quiet, parts, "sub_steps", 4.0 * G2.shape[1] * np.finfo(float).eps)

    def _play(self, G2, dt, flips, sub, still=False):
        """The magnetisation of every state after the waveform, ``sub`` Strang steps a step; ``still``: without any field."""
        n_t = G2.shape[1]
        on = 0.0 if still else 1.0
        tau = dt / sub
        doublings = sub.bit_length() - 1
        if sub == 1 << doublings and len(self.U) == 1 and \
                len(np.unique(G2)) * (doublings + 1) * len(self.x_state) < 8 * sub * G2.size:   # a product of matrices
                # does its sums about eight times faster than as many products with a vector
            return self._play_squared(G2, flips, tau, doublings, on)
        change = self.breakpoint_steps(tau)                              # the step at whose start each interval begins
        piece = 0
        alive = [lam > -EXTINCT / (0.5 * tau) if n_t else np.ones(len(lam), bool) for lam in self.lam]       # modes half a step leaves
        half = np.exp(0.5 * tau * self.lam[0][alive[0]])[:, None]
        U = self.U[0][:, alive[0]]
        UT = U.T
        y = (self.mass0 / self.sqrt_w).astype(complex)[:, None] * np.ones((1, G2.shape[0]))
        c = UT @ y                                                      # the symmetrised state's eigenbasis coefficients
        for k in range(n_t):
            if k in flips:                                              # the 180 conjugates the magnetisation
                c = UT @ np.conj(U @ c)
            V = np.exp(-tau * (self.R2_state[:, None] + 1j * on * (self.omega_state[:, None]
                                                                   + self.gamma * self.x_state[:, None] * G2[:, k])))
            for j in range(sub):                                        # Strang: half diffusion, potential, half diffusion
                while piece < len(change) and change[piece] == k * sub + j:
                    piece += 1                                          # the operator changes: carry the state over
                    y = U @ c
                    U = self.U[piece][:, alive[piece]]
                    UT = U.T
                    half = np.exp(0.5 * tau * self.lam[piece][alive[piece]])[:, None]
                    c = UT @ y
                c = half * (UT @ (V * (U @ (half * c))))
        y = U @ c
        if n_t in flips:
            y = np.conj(y)
        return y * self.sqrt_w[:, None]                                    # the magnetisation of each state

    def _play_squared(self, G2, flips, tau, doublings, on):
        """:meth:`_play` with each amplitude's step built once, its Strang step of ``tau`` squared ``doublings`` times."""
        half = (self.U[0] * np.exp(0.5 * tau * self.lam[0])) @ self.U[0].T
        steps = {}

        def step(amplitude):
            if amplitude not in steps:
                if len(steps) == 32:                                       # one matrix is 10 MB at 800 cells
                    del steps[next(iter(steps))]
                V = np.exp(-tau * (self.R2_state + 1j * on * (self.omega_state + self.gamma * self.x_state * amplitude)))
                P = (half * V) @ half
                for _ in range(doublings):
                    P = P @ P
                steps[amplitude] = P
            return steps[amplitude]

        y = (self.mass0 / self.sqrt_w).astype(complex)[:, None] * np.ones((1, G2.shape[0]))
        for k in range(G2.shape[1]):
            if k in flips:
                y = np.conj(y)
            for amplitude in np.unique(G2[:, k]):
                rows = G2[:, k] == amplitude
                y[:, rows] = step(float(amplitude)) @ y[:, rows]
        if G2.shape[1] in flips:
            y = np.conj(y)
        return y * self.sqrt_w[:, None]

    def breakpoint_steps(self, tau):
        """The index ``j`` of the step of ``tau`` seconds at whose start each permeability breakpoint falls, ``t_b = j
        tau`` (to a relative ``1e-9``); a breakpoint between two step boundaries is refused, naming the nearest."""
        tau = float(tau)
        j = np.rint(self.permeability_breakpoints / tau)
        off = np.abs(self.permeability_breakpoints - j * tau) > 1e-9 * np.maximum(self.permeability_breakpoints, tau)
        if np.any(off):
            b = float(self.permeability_breakpoints[np.argmax(off)])
            raise ValueError(f"the permeability breakpoint at {b!r} s is not on a boundary of the steps of {tau!r} s "
                             f"(the nearest is {float(np.rint(b / tau)) * tau!r} s): the operator changes at a step's "
                             f"start; choose dt and sub_steps so that every breakpoint is a whole number of steps")
        return [int(x) for x in j]
