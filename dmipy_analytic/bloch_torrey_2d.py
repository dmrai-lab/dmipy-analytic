"""The two-dimensional Bloch-Torrey equation in a square cell, periodic in x and y, with impermeable circular walls,
solved without walkers: the deterministic reference for packed cylinders, beside :mod:`dmipy_analytic.bloch_torrey`
(the same conventions: SI units, the gradient is the one played, an ideal 180 conjugates the magnetisation).

**The equation.** The transverse magnetisation ``m(x, t)`` of water in the cell obeys

    dm/dt = D lap m - i gamma (G(t) . x) m,      n . grad m = 0 on every wall,

``G(t)`` the gradient (T/m, any waveform of constant pieces, finite or instantaneous pulses), the water outside the
circles (``region="outside"``), inside them (``"inside"``, every circle a closed pore) or both, kept apart
(``"both"``; the signal is the sum over both, weighted by area). The initial state is uniform; the signal is the mean of
``m`` over the water at the end, a fraction of its value at the excitation.

**Periodic form.** With a gradient ``m`` is not periodic. Write ``m = exp(-i q(t) . x) u`` with ``dq/dt = gamma G(t)``
(``q`` in rad/m, ``q = 0`` at the excitation). Then ``u`` is periodic and obeys

    du/dt = D (grad - i q)^2 u,      n . (grad - i q) u = 0 on every wall

(the wall condition on ``m`` becomes the wall condition on ``u`` with ``-i q``: the natural condition of the weak form
below, not a Neumann condition on ``u``). A balanced waveform ends at ``q = 0`` and the signal is the mean of ``u``.
An instantaneous pulse is a jump of ``q`` at which ``u`` is continuous. An ideal 180 maps ``u -> conj(u)`` and ``q ->
-q``.

**The method.** Linear finite elements on a body-fitted triangle mesh (:mod:`dmipy_analytic.cell_mesh`: nodes on the
circles, tiles graded from the narrowest gap, periodic by construction). The weak form is, with ``M`` the mass matrix
and ``K`` the stiffness matrix of the linear hat functions and ``S_k[i, j] = int(phi_i d_k phi_j - phi_j d_k phi_i)``
(real, antisymmetric),

    M du/dt = -D (K + i q . S + |q|^2 M) u.

The matrix ``K + i q . S + |q|^2 M`` is Hermitian and positive semi-definite for every ``q``; ``1^T K = 0``, so with
``q = 0`` the integral of ``u`` (volume) is conserved to the accuracy of the linear solves, and a signal at
``q = 0`` is exactly 1. Volume enters through ``M`` only; the walls enter through the natural boundary condition, so a
wall is a wall wherever the mesh puts it, and the mesh puts it on the circle (its nodes lie on the circle and its
chords, the chord's area and length, are second order in the tile along the wall).

**Time.** TR-BDF2 (trapezoidal rule for the first ``2 - sqrt 2`` of the step, then BDF2): second order, self-starting,
and L-stable, so it damps the high modes that the jump at a pulse or the start of a ramp excites instead of letting them
ring, as the trapezoidal rule alone would. ``q`` is taken at the exact times of each stage, so a ramp in ``q`` costs
no extra order. Each stage is one Hermitian positive-definite solve; the factorisation (``direct``) or the diagonal
preconditioner (``cg``) is reused while ``q`` is constant.

**Its accuracy.** Second order in the tile and in the step: refining either by two leaves a quarter of the error.
``refine`` divides every tile; ``dt`` is the largest step (each constant piece of the waveform is cut into the
smallest whole number of equal steps of at most ``dt``). The tests state the error by halving both, and against the
closed forms the package holds (free water, the closed cylinder by the matrix method) and the long-time diffusivity
of a square array of cylinders (Perrins WT, McKenzie DR, McPhedran RC (1979), Proc. R. Soc. Lond. A 369:207-225).

**The long-time diffusivity without the time.** :func:`homogenised_diffusivity` gets the same number as
:meth:`BlochTorrey2D.long_time_diffusivity` from one elliptic problem per direction on the same matrices (homogenisation),
and states an error from a sequence of meshes.

The solver needs scipy (the ``special`` extra), imported inside it.
"""
import math
from typing import NamedTuple

import numpy as np

from .constants import GAMMA

__all__ = ["BlochTorrey2D", "HomogenisedDiffusivity", "NotConvergedError", "homogenised_diffusivity"]

_GAMMA_TR = 2.0 - math.sqrt(2.0)                                  # the TR-BDF2 splitting point (L-stable)
_DIRECT_LIMIT = 150_000                                          # nodes up to which "auto" factorises


def _convection(C):
    """The antisymmetric part ``C - C^T`` of the element matrix ``C[i, j] = int phi_i d_k phi_j``. This is the wall
    condition: the form ``int (grad u - i q u) . conj(grad v - i q v)`` carries ``n . (grad - i q) u = 0`` on every wall
    as its natural condition only in this antisymmetric form."""
    return C - C.transpose(0, 2, 1)


def _assemble(points, tri, n_nodes):
    """The linear-element matrices on the triangles ``points[tri]`` (``points`` shape ``(n_tri, 3, 2)`` with the
    seams closed, ``tri`` the node indices): returns the CSR pattern ``(indptr, indices)`` and the data of ``M``,
    ``K``, ``Sx``, ``Sy``, which share it."""
    from scipy import sparse
    x = points[..., 0]
    y = points[..., 1]
    two_a = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    flip = two_a < 0
    if np.any(flip):                                              # counter-clockwise, the sign of a hat's gradient
        tri = tri.copy()
        tri[flip, 1], tri[flip, 2] = tri[flip, 2], tri[flip, 1].copy()
        x = x.copy()
        y = y.copy()
        x[flip, 1], x[flip, 2] = x[flip, 2], x[flip, 1].copy()
        y[flip, 1], y[flip, 2] = y[flip, 2], y[flip, 1].copy()
        two_a = np.abs(two_a)
    if np.any(two_a <= 0):
        raise ValueError("a triangle of the mesh has no area")
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)       # 2A d_x phi_i
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)       # 2A d_y phi_i
    inv = 1.0 / (2.0 * two_a)[:, None, None]
    K = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) * inv
    M = (two_a / 24.0)[:, None, None] * (1.0 + np.eye(3))[None]
    Cx = np.broadcast_to(b[:, None, :] / 6.0, (len(b), 3, 3))                         # int phi_i d_x phi_j
    Cy = np.broadcast_to(c[:, None, :] / 6.0, (len(b), 3, 3))
    Sx = _convection(Cx)
    Sy = _convection(Cy)
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()
    out = []
    for A in (M, K, Sx, Sy):
        out.append(sparse.csr_matrix((A.reshape(-1), (rows, cols)), shape=(n_nodes, n_nodes)))
    M0 = out[0]
    for A in out[1:]:                                              # the same pattern: one set of indices
        if not (np.array_equal(A.indptr, M0.indptr) and np.array_equal(A.indices, M0.indices)):
            raise RuntimeError("the element matrices do not share a sparsity pattern")
    return M0.indptr, M0.indices, [A.data for A in out]


class BlochTorrey2D:
    """The 2-D Bloch-Torrey equation in a periodic square cell with circular walls:
    ``BlochTorrey2D(L, centers, radii, D, tile=...).signal(G, dt, direction)``.

    Parameters
    ----------
    cell_size : float
        The side ``L`` of the square cell, m.
    centers : array_like, shape (n, 2)
        The circles' centres, m, in the cell's frame (the cell is ``[0, L)^2``; any lattice image is wrapped).
    radii : array_like, shape (n,)
        The circles' radii, m. Circles must not overlap or touch. ``n = 0`` is free water.
    diffusivity : float
        The diffusivity ``D``, m^2/s.
    region : {"outside", "inside", "both"}
        The water meshed: outside every circle, inside the circles, or both kept apart.
    tile : float
        The largest tile edge, m, wanted far from every wall gap, at ``refine = 1``.
    gap_tiles : float
        The tiles across the narrowest gap at ``refine = 1`` (the wall spacing is the local gap over this, at most
        ``tile``).
    grade : float
        The growth of the tile with the distance from a wall.
    refine : float
        Every tile is divided by this (``refine = 2`` halves them, the narrowest gap then holds ``2 gap_tiles`` tiles).
    gamma : float
        The gyromagnetic ratio, rad/(s T).
    solver : {"auto", "direct", "cg"}
        The linear solver: a sparse LU factorisation, or conjugate gradients with the diagonal preconditioner
        (``tol`` its relative residual); ``auto``: direct up to 150 000 nodes.
    tol : float
        The relative residual of the iterative solves.
    mesh : CellMesh, optional
        A mesh already built (by :func:`dmipy_analytic.cell_mesh.build_cell_mesh`); the geometry arguments are then
        not used to build one.

    Attributes
    ----------
    mesh : CellMesh
    n_nodes, n_triangles : int
        The nodes and triangles of the meshed water.
    area : float
        The area of the meshed water as the mesh holds it, m^2 (the circles' polygon, second order in the tile).
    mass : ndarray, shape (n_nodes,)
        The row sums of ``M``: the area each node stands for (they sum to ``area``).
    """

    def __init__(self, cell_size, centers, radii, diffusivity, *, region="outside", tile, gap_tiles=2.0, grade=0.35,
                 refine=1.0, gamma=GAMMA, solver="auto", tol=1e-11, mesh=None):
        if solver not in ("auto", "direct", "cg"):
            raise ValueError(f"solver is 'auto', 'direct' or 'cg', not {solver!r}")
        if not diffusivity > 0:
            raise ValueError(f"the diffusivity is positive, not {diffusivity!r}")
        from .cell_mesh import build_cell_mesh
        self.D = float(diffusivity)
        self.gamma = float(gamma)
        self.L = float(cell_size)
        self.region = region
        self.refine = float(refine)
        self.tol = float(tol)
        if mesh is None:
            mesh = build_cell_mesh(self.L, centers, radii, region=region, tile=tile, gap_tiles=gap_tiles, grade=grade,
                                   refine=refine)
        self.mesh = mesh
        self._build()
        self.solver = ("direct" if self.n_nodes <= _DIRECT_LIMIT else "cg") if solver == "auto" else solver
        self._cache = {}
        self._pre = {}
        self.drop_tol = 1e-4
        self.fill_factor = 10

    def _build(self):
        mesh = self.mesh
        reg = mesh.region
        coords = mesh.triangle_coordinates()
        tri = mesh.triangles
        if self.region == "outside":
            keep = reg == -1
            node_of = tri
        elif self.region == "inside":
            keep = reg >= 0
            node_of = tri
        else:
            keep = np.ones(len(reg), bool)
            node_of = np.where((reg >= 0)[:, None], tri + mesh.n_nodes, tri)     # the two sides of a wall apart
        used, inv = np.unique(node_of[keep], return_inverse=True)
        inv = inv.reshape(-1)
        tri_local = inv.reshape(-1, 3)
        self.n_nodes = len(used)
        self.n_triangles = int(keep.sum())
        self._indptr, self._indices, (dM, dK, dSx, dSy) = _assemble(coords[keep], tri_local, self.n_nodes)
        self._dM, self._dK, self._dSx, self._dSy = dM, dK, dSx, dSy
        self.mass = np.add.reduceat(dM, self._indptr[:-1]) if len(dM) else np.zeros(0)
        self.area = float(self.mass.sum())
        # the region of each node, for the by-region readout
        node_region = np.empty(self.n_nodes, int)
        r3 = np.repeat(reg[keep], 3)
        node_region[inv] = r3
        self._node_region = node_region
        self._diag = None

    # ----- linear algebra ---------------------------------------------------------------------------------------
    def _matrix(self, coef, q):
        """``M + coef D (K + i q . S + |q|^2 M)`` as a complex CSR matrix on the shared pattern."""
        from scipy import sparse
        qx, qy = q
        data = ((1.0 + coef * self.D * (qx * qx + qy * qy)) * self._dM + coef * self.D * self._dK
                + (1j * coef * self.D) * (qx * self._dSx + qy * self._dSy))
        return sparse.csr_matrix((data, self._indices, self._indptr), shape=(self.n_nodes, self.n_nodes))

    def _solver_for(self, coef, q):
        """A function ``solve(b)`` for ``M + coef D a(q)``; kept while ``q`` and ``coef`` are those of the last call."""
        key = (round(coef, 15), q[0], q[1])
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        A = self._matrix(coef, q)
        if self.solver == "direct":
            from scipy.sparse.linalg import splu
            lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A")
            solve = lu.solve
        else:
            from scipy.sparse.linalg import cg
            pre = self._preconditioner(coef)
            tol = self.tol
            counter = self._cg_iterations = getattr(self, "_cg_iterations", [0])

            def solve(b, A=A, pre=pre):
                def count(_):
                    counter[0] += 1
                x, info = cg(A, b, rtol=tol, atol=0.0, M=pre, maxiter=5000, callback=count)
                if info != 0:
                    raise RuntimeError(f"conjugate gradients did not reach the tolerance {tol!r} ({info})")
                return x
        if len(self._cache) > 6:
            self._cache.clear()
        self._cache[key] = solve
        return solve

    def _preconditioner(self, coef):
        """An incomplete LU factorisation of the real matrix ``M + coef D K`` (the ``q``-free part), kept per ``coef``:
        the preconditioner of the conjugate gradients on ``M + coef D a(q)`` for any ``q``."""
        from scipy import sparse
        from scipy.sparse.linalg import LinearOperator, spilu
        key = round(coef, 15)
        hit = self._pre.get(key)
        if hit is not None:
            return hit
        P = sparse.csc_matrix((self._dM + coef * self.D * self._dK, self._indices, self._indptr),
                              shape=(self.n_nodes,) * 2)
        if len(self._pre) > 3:
            self._pre.clear()
        ilu = spilu(P, drop_tol=self.drop_tol, fill_factor=self.fill_factor, permc_spec="MMD_AT_PLUS_A")

        def apply(v):
            v = np.asarray(v)
            return ilu.solve(np.ascontiguousarray(v.real)) + 1j * ilu.solve(np.ascontiguousarray(v.imag))
        op = LinearOperator(P.shape, matvec=apply, dtype=complex)
        self._pre[key] = op
        return op

    def _step(self, u, tau, q0, g):
        """One TR-BDF2 step of ``tau`` from ``q0`` with ``dq/dt = g`` (rad/m/s)."""
        gam = _GAMMA_TR
        q_mid = (q0[0] + gam * tau * g[0], q0[1] + gam * tau * g[1])
        q_end = (q0[0] + tau * g[0], q0[1] + tau * g[1])
        # stage 1: trapezoid over gam*tau
        rhs = self._matrix(-0.5 * gam * tau, q0) @ u
        u_star = self._solver_for(0.5 * gam * tau, q_mid)(rhs)
        # stage 2: BDF2 over the rest
        c1 = 1.0 / (gam * (2.0 - gam))
        c0 = (1.0 - gam) ** 2 / (gam * (2.0 - gam))
        rhs2 = self._apply_mass(c1 * u_star - c0 * u)
        coef = (1.0 - gam) / (2.0 - gam) * tau
        return self._solver_for(coef, q_end)(rhs2), q_end

    def _apply_mass(self, v):
        from scipy import sparse
        return sparse.csr_matrix((self._dM, self._indices, self._indptr), shape=(self.n_nodes,) * 2) @ v

    # ----- the waveform ------------------------------------------------------------------------------------------
    def run(self, ops, dt, rest_dt=None):
        """Play a list of operations on the uniform initial state and return ``(u, q)`` at the end.

        ``("hold", T, gx, gy)`` a constant gradient ``(gx, gy)`` (T/m) for ``T`` s, cut into the fewest equal steps of at
        most ``dt``; ``("kick", qx, qy)`` an instantaneous pulse adding ``(qx, qy)`` rad/m; ``("flip",)`` an ideal 180
        (``u -> conj(u)``, ``q -> -q``). ``rest_dt``: the largest step of a hold without gradient (``q`` constant), when it
        should differ from ``dt`` (the water there only relaxes slowly; default: ``dt``).
        """
        if not dt > 0:
            raise ValueError(f"dt is positive, not {dt!r}")
        u = np.ones(self.n_nodes, dtype=complex)
        q = (0.0, 0.0)
        for op in ops:
            kind = op[0]
            if kind == "hold":
                T, gx, gy = float(op[1]), float(op[2]), float(op[3])
                if T < 0:
                    raise ValueError("a hold has a nonnegative duration")
                if T == 0:
                    continue
                step = dt if (rest_dt is None or gx != 0.0 or gy != 0.0) else float(rest_dt)
                n = max(1, int(math.ceil(T / step * (1.0 - 1e-9))))
                tau = T / n
                g = (self.gamma * gx, self.gamma * gy)
                for _ in range(n):
                    u, q = self._step(u, tau, q, g)
            elif kind == "kick":
                q = (q[0] + float(op[1]), q[1] + float(op[2]))
            elif kind == "flip":
                u = np.conj(u)
                q = (-q[0], -q[1])
            else:
                raise ValueError(f"unknown operation {kind!r}")
        return u, q

    def _readout(self, u, q, by_region):
        w = self.mass
        if by_region:
            out = {}
            for r in np.unique(self._node_region):
                sel = self._node_region == r
                out[int(r)] = complex(np.sum(w[sel] * u[sel]) / self.area)
            return out
        return complex(np.sum(w * u) / self.area)

    def signal(self, G, dt, direction=(1.0, 0.0), *, refocus=(), by_region=False, rest_dt=None):
        """(``by_region``: a dict ``{-1: outside, j: inside circle j}`` of each region's share of the total, summing to
        the signal.) The complex signal after the gradient ``G`` played for ``len(G)`` steps of ``dt`` along ``direction``.

        ``G`` are the physical amplitudes (T/m) held constant over each step of ``dt``; ``refocus`` the step indices
        before which an ideal 180 conjugates the magnetisation (``0 .. len(G)``). The step of the solver is ``dt``
        (use :meth:`signal_pieces` for pieces longer than the step wanted). The cell does not have to end balanced: the
        signal is then the mean of ``m``, the phase ``exp(-i q . x)`` included, and the mean of ``u`` times that is not
        what this returns, so a ``q`` left at the end is refused.
        """
        G = np.asarray(G, dtype=float).ravel()
        d = np.asarray(direction, dtype=float)
        d = d / np.hypot(*d)
        flips = sorted(int(k) for k in refocus)
        ops: list[tuple] = []
        for k, g in enumerate(G):
            if k in flips:
                ops.append(("flip",))
            ops.append(("hold", dt, g * d[0], g * d[1]))
        if len(G) in flips:
            ops.append(("flip",))
        return self.signal_ops(ops, dt, by_region=by_region, rest_dt=rest_dt)

    def signal_pieces(self, durations, gradients, dt, *, refocus=(), by_region=False, rest_dt=None):
        """The signal of a waveform of constant pieces: piece ``k`` lasts ``durations[k]`` s with the gradient vector
        ``gradients[k]`` (T/m, shape ``(n, 2)``); each is cut into the fewest equal steps of at most ``dt``. ``refocus``
        holds the piece indices before which a 180 is played (``len(durations)``: after the last)."""
        durations = np.asarray(durations, dtype=float).ravel()
        gradients = np.asarray(gradients, dtype=float).reshape(len(durations), 2)
        flips = {int(k) for k in refocus}
        ops: list[tuple] = []
        for k, (T, g) in enumerate(zip(durations, gradients)):
            if k in flips:
                ops.append(("flip",))
            ops.append(("hold", T, g[0], g[1]))
        if len(durations) in flips:
            ops.append(("flip",))
        return self.signal_ops(ops, dt, by_region=by_region, rest_dt=rest_dt)

    def signal_instantaneous(self, times, q_kicks, t_end, dt, *, by_region=False, rest_dt=None):
        """The signal of instantaneous pulses: at ``times[k]`` (s, increasing) ``q`` jumps by ``q_kicks[k]`` (rad/m,
        shape ``(n, 2)``); the signal is read at ``t_end``. Between the kicks the water diffuses with ``q`` constant,
        in steps of at most ``dt``."""
        times = np.asarray(times, dtype=float).ravel()
        kicks = np.asarray(q_kicks, dtype=float).reshape(len(times), 2)
        if np.any(np.diff(times) < 0) or (len(times) and (times[0] < 0 or times[-1] > t_end)):
            raise ValueError("the kick times increase within [0, t_end]")
        ops: list[tuple] = []
        t = 0.0
        for tk, kk in zip(times, kicks):
            ops.append(("hold", tk - t, 0.0, 0.0))
            ops.append(("kick", kk[0], kk[1]))
            t = tk
        ops.append(("hold", t_end - t, 0.0, 0.0))
        return self.signal_ops(ops, dt, by_region=by_region, rest_dt=rest_dt)

    def signal_ops(self, ops, dt, *, by_region=False, rest_dt=None):
        """The signal of a list of operations (see :meth:`run`), read at the end; ``q`` must have returned to zero."""
        u, q = self.run(ops, dt, rest_dt)
        scale = self._max_q(ops)
        if abs(q[0]) > 1e-9 * scale or abs(q[1]) > 1e-9 * scale:
            raise ValueError(f"the waveform ends with q = ({q[0]!r}, {q[1]!r}) rad/m, not zero: it is not balanced")
        return self._readout(u, q, by_region)

    def _max_q(self, ops):
        q = np.zeros(2)
        top = 0.0
        for op in ops:
            if op[0] == "hold":
                q = q + self.gamma * op[1] * np.array([op[2], op[3]])
            elif op[0] == "kick":
                q = q + np.array([op[1], op[2]])
            elif op[0] == "flip":
                q = -q
            top = max(top, float(np.hypot(*q)))
        return top

    def long_time_diffusivity(self, t1, t2, q, dt, direction=(1.0, 0.0)):
        """The effective diffusivity of the meshed water at long times, from the decay between two diffusion times:
        a small ``q`` is kicked in and out at ``0`` and ``t``, ``D_eff = ln(S(t1) / S(t2)) / (q^2 (t2 - t1))`` (``q``
        rad/m along ``direction``, small against ``1 / L``). Valid when ``t1`` is long against the time to equilibrate
        the cell; the correction is exponentially small in ``t1``."""
        d = np.asarray(direction, dtype=float)
        d = d / np.hypot(*d)
        s = []
        for t in (t1, t2):
            s.append(self.signal_instantaneous([0.0, t], [q * d, -q * d], t, dt).real)
        return math.log(s[0] / s[1]) / (q * q * (t2 - t1))


class NotConvergedError(RuntimeError):
    """:func:`homogenised_diffusivity` did not reach the wanted error within the levels allowed."""


class HomogenisedDiffusivity(NamedTuple):
    """The result of :func:`homogenised_diffusivity`.

    ``tensor``: the 2x2 ``D_eff / D`` per unit of water, on the finest mesh. ``error``: the estimated error of its
    largest entry (see the function). ``levels``: the ``refine`` of every mesh used (1, 2, 4, ...). ``nodes``: the nodes
    of each. ``tensors``: the tensor on each level. ``changes``: the largest entry-wise change from each level to the
    next (one fewer than the levels)."""
    tensor: np.ndarray
    error: float
    levels: tuple
    nodes: tuple
    tensors: tuple
    changes: tuple


def _flux_load(model, k):
    """``g_k = S_k 1``, the load of the cell problem in direction ``k``: the weak form of
    ``div(grad chi_k + e_k) = 0`` with ``n . (grad chi_k + e_k) = 0`` on the walls is ``K chi_k = S_k 1``, since
    ``(S_k 1)_i = -int d_k phi_i``. The wall condition is carried by this load (the integral of ``e_k . grad phi_i`` over
    the water, wall nodes included) and nowhere else."""
    from scipy import sparse
    S = model._dSx if k == 0 else model._dSy
    return sparse.csr_matrix((S, model._indices, model._indptr), shape=(model.n_nodes,) * 2) @ np.ones(model.n_nodes)


def _solve_cell_problems(model):
    """The two periodic correctors ``chi_x, chi_y`` of ``model`` (``region='outside'``) by its own stiffness matrix
    ``K`` and its solver choice. ``K`` is singular (constants): node 0 is pinned, which leaves every gradient and the
    loads (their sum is zero) unchanged."""
    from scipy import sparse
    from scipy.sparse.linalg import LinearOperator, cg, spilu, splu
    n = model.n_nodes
    K = sparse.csr_matrix((model._dK, model._indices, model._indptr), shape=(n, n))[1:, 1:].tocsc()
    loads = [_flux_load(model, 0), _flux_load(model, 1)]
    if model.solver == "direct":
        solve = splu(K, permc_spec="MMD_AT_PLUS_A").solve
    else:
        ilu = spilu(K, drop_tol=model.drop_tol, fill_factor=model.fill_factor, permc_spec="MMD_AT_PLUS_A")
        pre = LinearOperator(K.shape, matvec=ilu.solve, dtype=float)

        def solve(b):
            x, info = cg(K, b, rtol=model.tol, atol=0.0, M=pre, maxiter=5000)
            if info != 0:
                raise RuntimeError(f"conjugate gradients did not reach the tolerance {model.tol!r} ({info})")
            return x
    chis = []
    for g in loads:
        chi = np.zeros(n)
        chi[1:] = solve(g[1:])
        chis.append(chi)
    return loads, chis


def _tensor(model):
    """``D_eff / D`` of one mesh: ``delta_ij + mean over the water of d_j chi_i``, and the mean is over the water,
    ``model.area`` (the area of the meshed outside water), not over the cell."""
    loads, chis = _solve_cell_problems(model)
    T = np.eye(2)
    for i in range(2):
        for j in range(2):
            T[i, j] -= float(loads[j] @ chis[i]) / model.area
    return T


def _halving_error(changes):
    """The error left after the last of ``changes``, by the factor at which they are seen to fall: at most second order's 4;
    the last change itself where there is one only; without limit where they do not fall."""
    last = changes[-1]
    if len(changes) < 2 or last == 0.0:
        return last
    if last >= changes[-2]:
        return math.inf
    return last / (min(changes[-2] / last, 4.0) - 1.0)


def homogenised_diffusivity(cell_size, centers, radii, *, tile, tolerance=1e-3, max_levels=4, gap_tiles=2.0, grade=0.35,
                            solver="auto", tol=1e-11):
    """The long-time diffusivity tensor of the water outside a periodic cell of circles, from one elliptic problem per
    direction (homogenisation), with an error estimated from a sequence of meshes.

    For each direction ``i`` the periodic ``chi_i`` solves ``div(grad chi_i + e_i) = 0`` in the water with
    ``n . (grad chi_i + e_i) = 0`` on the walls, and ``D_eff_ij / D = mean over the water of (e_i + grad chi_i) . e_j``.
    It is the limit that :meth:`BlochTorrey2D.long_time_diffusivity` reads from the decay between two long times, with no
    time and no ``q``; it uses the stiffness and convection matrices that class assembles (``BlochTorrey2D`` with
    ``region="outside"``) and its solver choice, so the walls are those of its mesh.

    **Per unit of WATER, not of area.** The result is ``D_eff / D`` of the water outside the circles (the inverse
    tortuosity: ``1`` for a cell with no circle, below ``1`` otherwise). The conductivity of the cell as a whole, per
    unit of area, is this times the water fraction ``1 - sum(pi r^2) / L^2``.

    The tensor is computed on meshes of ``refine = 1, 2, 4, ...`` (every tile halved each time, as
    :class:`BlochTorrey2D` does) until the error stated from the last halving is small enough. A change that falls by a
    factor ``f`` per halving leaves ``d / (f - 1)`` after the last change ``d``; second order is ``f = 4``. In narrow gaps
    the coarse meshes fall more slowly, so ``f`` is taken from the last two changes and never above 4 (:func:`_halving_error`),
    and with one halving only, where ``f`` is unknown, the change itself is stated. It is an estimate from a sequence of
    meshes, not a bound.

    Parameters
    ----------
    cell_size, centers, radii, tile, gap_tiles, grade, solver, tol
        As :class:`BlochTorrey2D` (SI units; ``tile`` is the largest tile edge at ``refine = 1``). ``D`` is not needed:
        the result is relative to it.
    tolerance : float
        The wanted ``error``, absolute, on the entries of ``D_eff / D``.
    max_levels : int
        The most meshes used (at least 2: one halving is needed to state an error); the finest has ``refine =
        2 ** (max_levels - 1)``. Mind the cost: each level has about four times the nodes of the one before.

    Returns
    -------
    HomogenisedDiffusivity
        ``tensor`` (2x2, symmetric), ``error``, ``levels``, ``nodes``, ``tensors`` and ``changes``.

    Raises
    ------
    NotConvergedError
        If ``error`` is still above ``tolerance`` after ``max_levels`` levels; the message names the levels, the error
        reached and the tolerance.
    """
    if not tolerance > 0:
        raise ValueError(f"tolerance is positive, not {tolerance!r}")
    if int(max_levels) != max_levels or max_levels < 2:
        raise ValueError(f"max_levels is a whole number of at least 2 (one halving states an error), not {max_levels!r}")
    levels, nodes, tensors, changes = [], [], [], []
    error = math.inf
    for level in range(int(max_levels)):
        refine = 2.0 ** level
        model = BlochTorrey2D(cell_size, centers, radii, 1.0, region="outside", tile=tile, gap_tiles=gap_tiles,
                              grade=grade, refine=refine, solver=solver, tol=tol)
        T = _tensor(model)
        levels.append(refine)
        nodes.append(model.n_nodes)
        tensors.append(T)
        if level:
            changes.append(float(np.max(np.abs(T - tensors[-2]))))
            error = _halving_error(changes)
            if error <= tolerance:
                return HomogenisedDiffusivity(T, error, tuple(levels), tuple(nodes), tuple(tensors), tuple(changes))
    raise NotConvergedError(f"the diffusivity tensor did not reach the error {tolerance:g} within {max_levels} levels "
                            f"(refine {levels}): the error estimated from the last halving is {error:g}; "
                            f"use a smaller tile, a larger tolerance or more levels")
