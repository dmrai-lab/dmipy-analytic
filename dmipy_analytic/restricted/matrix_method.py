"""The eigenmode (matrix) solution of restricted diffusion in a planar, cylindrical or spherical pore under a
generalised gradient waveform -- Callaghan's 1997 matrix formalism (J. Magn. Reson. 129:74-84), extended to these
three pores by Codd & Callaghan 1999 (J. Magn. Reson. 137:358-372, doi:10.1006/jmre.1998.1679), and restated by
Barzykin 1999 (J. Magn. Reson. 139:342-353) and Grebenkov's review (Rev. Mod. Phys. 79:1077-1137, 2007).

The Bloch-Torrey equation ``dm/dt = D grad^2 m - i gamma (g(t).r) m`` with reflecting (Neumann) walls is solved in the
Laplacian eigenbasis: expand ``m`` in the orthonormal eigenfunctions of the pore (``u_0`` constant, eigenvalue 0).
Over a step of duration ``tau`` at a constant gradient ``g`` along the measured axis the coefficients advance by
``c <- exp(-tau (D Lambda + i gamma g B)) c``, with ``Lambda`` the eigenvalues and ``B_{mn} = <u_m| ghat.r |u_n>`` the
position-projection matrix; the signal is the echo's ``(0, 0)`` entry of the ordered propagator product. This is exact
up to the number of eigenmodes kept, which are checked at a larger basis by :func:`matrix_restricted_signal`; the Gaussian-phase models
(Van Gelderen for the cylinder, Murday-Cotts for the sphere) are its low-b limit, Callaghan's narrow-pulse expression
its short-delta limit.

A piecewise-constant waveform has a handful of distinct RUNS of constant amplitude, so the exact product costs one
matrix exponential per run (:func:`_runs`) rather than one per sample -- a slew-limited PGSE has a few amplitudes from
its ramps but just as few runs and stays exact at that cost. A waveform whose amplitude changes at (almost) every
sample (an OGSE cosine) is genuinely dense; past ``_MAX_EXACT_RUNS`` runs the step's exponential is interpolated in the
amplitude of the gradient (:func:`_dense_steps`), with an error below rounding, so the signal is that of the same steps. Only
in a basis too large for that (:func:`_table_fits`) are the steps split into diffusion and precession, halved until the
signal and its loss stand still, or refused. A waveform is the effective one (the sign of
each lobe after a refocusing pulse folded in), or the one as played with the ideal 180s as conjugations of the
magnetisation (``refocus``): one propagation (:func:`_echo`) serves every pore.

**Turning waveforms.** :func:`matrix_restricted_signal` also accepts one effective gradient vector per step in a
sphere or a cylinder. The sphere uses all magnetic orders of the shared double diffusion encoding (DDE) basis,
with the position matrix along the polar axis rotated to the other two Cartesian axes. The cylinder uses the cosine
and sine modes across the pore, with a separate free-diffusion factor along its axis. Every vector step uses the matrix exponential for its constant gradient, including waveforms with more than 64
runs. Dense propagation reuses equal gradient propagators, with powers for differing run lengths. Larger bases
use sparse exponential actions on the mode coefficients. A pause uses diagonal mode decay.

For example, take a radius of 8 µm, ``D = 3 µm²/ms``, and sample
``0.2 * (cos(2πu) sin(πu), sin(2πu) sin(πu), 0.8 cos(3πu))`` T/m at the midpoints of 30 equal steps over
15 ms, with ``u`` the fraction of the total time. The absolute changes in signal for the two refinements are:

========  ==================================  ============================
Pore      More angular and radial modes       Resample at half the step
========  ==================================  ============================
Sphere    (6, 5) to (7, 6), 1.15e-6           7.59e-4
Cylinder  (12, 6) to (14, 8), 3.92e-7         8.48e-4
========  ==================================  ============================

Splitting each original constant step into two identical half-steps gives the same signal at the displayed
precision. The fixed pairs (6, 5) and (12, 6) retain 245 sphere or 150 cylinder modes for these timings. On an AMD Ryzen 7 PRO
8700GE, the full call with cached radial quadrature takes about 1.3 s (sphere) or 0.32 s (cylinder) of CPU time with
one BLAS thread. A 30-step waveform with two constant lobes and a pause takes about 0.10 s or 0.025 s,
respectively, at the same truncation.

:class:`PeriodicPore` is the closed curve walked along its arc length: the Fourier modes of the circle of its
perimeter, and a position matrix per axis of the curve's plane built from the Fourier coefficients of its coordinates
(the circle, or the closed polygon through given points). It is the cross-section of the surface of a straight tube
(:mod:`dmipy_analytic.restricted.surface`).

The eigenvalue roots and the dimensionless position matrix are quadratured once per ``(shape, n_modes)`` on the UNIT
geometry (radius or thickness 1) and cached; a pore of size ``a`` reads ``lambda = lambda_unit / a**2`` and
``B = a * B_unit`` (a scalar times a cached matrix, not a requadrature), so a sweep over pore size pays one
eigendecomposition. The eigenfunction norms and ``B`` use direct quadrature at ordinary truncations and closed-form
integrals at high orders. The numerical approximations are the mode truncation and the quadrature resolution.

The public short-time oracle of restricted diffusion is :func:`short_time_diffusivity` -- Mitra, Sen, Schwartz &
Le Doussal's universal leading term ``D(t)/D0 = 1 - 4/(3 d sqrt(pi)) (S/V) sqrt(D0 t)``, with ``d`` the pore's
dimension -- and the surface-to-volume helpers of the three pores (:func:`plane_surface_to_volume`,
:func:`cylinder_surface_to_volume`, :func:`sphere_surface_to_volume`).

**Assumptions.** Impermeable walls without surface relaxivity (the Neumann condition), the magnetisation uniform in
the pore at the start, one free diffusivity ``D`` inside, no relaxation, and a gradient along one fixed axis given as
its amplitude per step (piecewise constant over each step ``dt``): the plane's normal, a direction perpendicular to the
cylinder's axis, any direction for the sphere. A vector waveform can turn in a sphere or cylinder. The periodic pore
takes both axes of its curve's plane. A pore's size is the plates' separation (plane) or its diameter (cylinder, sphere); a periodic
pore is the circle's diameter or the outline's points, in metres.

The forms need scipy (the ``special`` extra), imported inside them.
"""
from __future__ import annotations

from collections import Counter
from functools import cached_property, lru_cache
import warnings
from math import ceil, gcd
from time import perf_counter
from typing import NamedTuple

import numpy as np

from .._extras import need
from ..epg import rf_operator
from ..constants import GAMMA

#: Quadrature nodes across the unit pore's radius/thickness and around its angle.
RADIAL_NODES = 4000
ANGULAR_NODES = 2048

#: The run-product path costs one matrix exponential per run of constant amplitude (``_runs``), not per
#: distinct amplitude -- a slew-limited PGSE has a handful of amplitudes from its ramps but just as few runs
#: (12 at 200 T/m/s, 32 at 50 T/m/s) and is exact at that cost. A waveform whose amplitude changes at (almost) every
#: sample -- an OGSE cosine, ~1000 runs at n_t=1000 -- is genuinely dense, and past this ceiling the steps' exponentials
#: come from a table in the amplitude (:func:`_dense_steps`).
_MAX_EXACT_RUNS = 64
#: The largest sum of cubed states over the exponentials of such a table (seconds, not minutes), the bound its
#: interpolation error keeps to (rounding's own size over a step), and the largest table.
_MAX_TABLE_WORK = 4e8
_TABLE_ERROR = 1e-15
_MAX_TABLE_NODES = 120
#: A split waveform is refined until halving its step moves the loss ``1 - |S|`` by less than this share of it, at most this
#: many times.
_SPLIT_LOSS_TOL = 1e-3
_MAX_SPLIT_HALVINGS = 6

__all__ = ["MatrixPore", "AnnulusPore", "PeriodicPore", "polygon_fourier", "matrix_restricted_signal",
           "matrix_restricted_batch", "ModeConvergence", "cylinder_neumann_roots", "sphere_neumann_roots", "annulus_neumann_roots",
           "short_time_diffusivity", "plane_surface_to_volume", "cylinder_surface_to_volume",
           "sphere_surface_to_volume", "DEFAULT_MODES", "VECTOR_DEFAULT_MODES", "ANNULUS_DEFAULT_MODES"]


def cylinder_neumann_roots(m, n_roots):
    """The first ``n_roots`` non-negative roots of ``J_m'(x) = 0``; ``m = 0`` includes the constant mode at 0: the
    Neumann eigenvalues of the unit disk, ``lambda = x^2`` for the mode ``J_m(x r) cos(m theta)``. ``n_roots`` is at
    least 1; for ``m = 0`` one root is the constant mode alone."""
    special = need("scipy.special")
    if n_roots < 1:
        raise ValueError(f"n_roots must be at least 1, not {n_roots}")
    if m == 0:
        return np.concatenate([[0.0], special.jnp_zeros(0, n_roots - 1)]) if n_roots > 1 else np.zeros(1)
    return special.jnp_zeros(m, n_roots)


def sphere_neumann_roots(l, n_roots):
    """The first ``n_roots`` non-negative roots of ``j_l'(x) = 0``; ``l = 0`` includes the constant mode at 0: the
    Neumann eigenvalues of the unit ball, ``lambda = x^2`` for the mode ``j_l(x r) P_l(cos theta)``. Bracketed
    above the angular turning point and refined by Brent's method. ``n_roots`` is at least 1; for ``l = 0`` one root is the constant
    mode alone."""
    special = need("scipy.special")
    brentq = need("scipy.optimize").brentq
    if n_roots < 1:
        raise ValueError(f"n_roots must be at least 1, not {n_roots}")
    wanted = n_roots - 1 if l == 0 else n_roots               # the constant mode of l = 0 is the first of the n_roots
    if wanted == 0:
        return np.zeros(1)
    xs = np.linspace(1e-6, 4 * (n_roots + l + 2) + 20, 40000)
    # The radial Rayleigh quotient bounds the first nonconstant eigenvalue below by l(l+1). Below it the derivative
    # can underflow to zero and look like a root.
    xs = xs[xs >= np.sqrt(l * (l + 1.0))]
    sign = np.sign(special.spherical_jn(l, xs, derivative=True))
    roots = [brentq(lambda x: special.spherical_jn(l, x, derivative=True), xs[i], xs[i + 1])
             for i in np.flatnonzero(np.diff(sign))[:wanted]]
    if len(roots) != wanted:
        raise ValueError(f"n_modes: could not find {n_roots} sphere roots at angular order {l}")
    roots = np.asarray(roots)
    return np.concatenate([[0.0], roots]) if l == 0 else roots


def annulus_neumann_roots(m, ratio, n_roots):
    """The first ``n_roots`` non-negative roots of the Neumann condition on the annulus ``ratio <= r <= 1`` at the
    angular order ``m``, ``J_m'(x ratio) Y_m'(x) - J_m'(x) Y_m'(x ratio) = 0``: the eigenvalues ``lambda = x^2`` of the
    modes ``[J_m(x r) Y_m'(x) - Y_m(x r) J_m'(x)] cos(m theta)``; ``m = 0`` includes the constant mode at 0.
    ``0 < ratio < 1``; ``n_roots`` is at least 1.

    The cross product has no root below ``x = m`` (the Rayleigh quotient of a mode of order ``m`` on radii at most 1
    is at least ``m^2``) and its roots are separated by about ``pi / (1 - ratio)`` (the wall-to-wall wavenumber), so
    it is bracketed from ``m`` on a grid of a hundredth of that spacing and each sign change refined by Brent's
    method."""
    special = need("scipy.special")
    brentq = need("scipy.optimize").brentq
    if n_roots < 1:
        raise ValueError(f"n_roots must be at least 1, not {n_roots}")
    rho = float(ratio)
    if not 0.0 < rho < 1.0:
        raise ValueError(f"an annulus's ratio of inner to outer radius lies strictly between 0 and 1, not {ratio!r}")

    def cross(x):
        return (special.jvp(m, x * rho) * special.yvp(m, x) - special.jvp(m, x) * special.yvp(m, x * rho))

    roots = [0.0] if m == 0 else []
    h = np.pi / (1.0 - rho) / 100.0
    lo = max(float(m), 1e-6)
    while len(roots) < n_roots:
        xs = lo + h * np.arange(1, 1001)
        f = cross(xs)
        if not np.all(np.isfinite(f)):
            raise ValueError(f"the annulus's cross product overflows at order {m} and ratio {rho}: the inner wall is "
                             f"too close to the axis for the Bessel functions of the second kind")
        f0 = cross(lo)
        prev = np.concatenate([[f0], f[:-1]])
        for i in np.flatnonzero(np.sign(prev) * np.sign(f) < 0):
            a = lo if i == 0 else xs[i - 1]
            roots.append(brentq(cross, a, xs[i], xtol=1e-14, rtol=1e-15))
            if len(roots) >= n_roots:
                break
        lo = xs[-1]
    return np.asarray(roots[:n_roots])


def plane_surface_to_volume(half_thickness):
    r"""The surface-to-volume ratio of the plane pore -- two parallel plates -- of half-thickness
    ``half_thickness``, 1/m: ``1/L``, the two walls over the plates' full separation ``2L``.

    Parameters
    ----------
    half_thickness : float or array_like
        The distance from the midplane to each plate, m; the plates' separation (the ``size`` of
        :class:`MatrixPore`) is twice this.

    The ratio of the wall area to the enclosed volume; the same ratio
    :func:`dmipy_analytic.relaxation.surface_to_volume` gives at the separation ``2L``.
    """
    L = np.asarray(half_thickness, dtype=float)
    if np.any(~np.isfinite(L)) or np.any(L <= 0.0):
        raise ValueError(f"the half-thickness is a positive finite length, not {half_thickness!r}")
    return 1.0 / L


def cylinder_surface_to_volume(radius):
    r"""The surface-to-volume ratio of the cylinder pore of ``radius``, 1/m: ``2/R``, the wall over the
    cross-section per unit length along the axis.

    Parameters
    ----------
    radius : float or array_like
        The cylinder's radius, m (half its ``size`` in :class:`MatrixPore`).

    The ratio of the wall area to the enclosed volume; the same ratio
    :func:`dmipy_analytic.relaxation.surface_to_volume` gives at the diameter ``2R``.
    """
    R = np.asarray(radius, dtype=float)
    if np.any(~np.isfinite(R)) or np.any(R <= 0.0):
        raise ValueError(f"the radius is a positive finite length, not {radius!r}")
    return 2.0 / R


def sphere_surface_to_volume(radius):
    r"""The surface-to-volume ratio of the sphere pore of ``radius``, 1/m: ``3/R``, the wall area
    ``4 pi R^2`` over the volume ``4 pi R^3 / 3``.

    Parameters
    ----------
    radius : float or array_like
        The sphere's radius, m (half its ``size`` in :class:`MatrixPore`).

    The ratio of the wall area to the enclosed volume; the same ratio
    :func:`dmipy_analytic.relaxation.surface_to_volume` gives at the diameter ``2R``.
    """
    R = np.asarray(radius, dtype=float)
    if np.any(~np.isfinite(R)) or np.any(R <= 0.0):
        raise ValueError(f"the radius is a positive finite length, not {radius!r}")
    return 3.0 / R


def _real_array(name, value):
    """``value`` as a float array, refused BY NAME unless it is a real number or array of real numbers (a string,
    a bool, a complex or an object array is not a physical value and is not converted)."""
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        arr = np.asarray(value, dtype=object)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} is a real number or array of real numbers, not {value!r}")
    return arr.astype(float)


def short_time_diffusivity(surface_to_volume, D0, t, dims):
    r"""The universal short-time limit of the apparent diffusivity of water restricted by impermeable walls,
    ``D(t)/D0 = 1 - 4/(3 d sqrt(pi)) (S/V) sqrt(D0 t)``: the leading term of an expansion in ``sqrt(t)``,
    valid while the rms displacement ``sqrt(2 D0 t)`` is small against the pore size.

    Parameters
    ----------
    surface_to_volume : float or array_like
        The pore's ratio of wall area to volume S/V, 1/m (:func:`plane_surface_to_volume`,
        :func:`cylinder_surface_to_volume`, :func:`sphere_surface_to_volume`).
    D0 : float or array_like
        The free (unrestricted) diffusivity, m^2/s.
    t : float or array_like
        The diffusion time, s.
    dims : {1, 2, 3}
        The dimension of the pore: 1 for the plane (the slab), 2 for the cylinder, 3 for the sphere.

    Returns
    -------
    float or array_like
        The ratio ``D(t)/D0`` (dimensionless); the apparent diffusivity itself is ``D0`` times the result.
        At ``t = 0`` the ratio is exactly 1 (free diffusion).

    Assumes impermeable walls without surface relaxivity and a diffusion time short enough that only the
    leading term of the expansion matters. Source: Mitra PP, Sen S, Schwartz LM, Le Doussal P (1992),
    Phys. Rev. Lett. 68:3555-3558, doi:10.1103/PhysRevLett.68.3555, Eq. (3) ("Diffusion propagator as a probe of the
    structure of porous media"). The expansion is for the trace of the displacement covariance; a fixed-axis
    diffusivity has the same leading coefficient when the squared projection of the wall normal on that axis
    averages to ``1/d`` over the wall, as it does for the plane along its normal and for a cylinder or a sphere
    along any transverse axis.
    """
    if isinstance(dims, (bool, np.bool_)) or not isinstance(dims, (int, np.integer)) or dims not in (1, 2, 3):
        raise ValueError(f"dims is the pore's dimension, a scalar integer -- 1 (plane), 2 (cylinder) or 3 (sphere) "
                         f"-- not {dims!r}")
    sv = _real_array("surface_to_volume (the surface-to-volume ratio)", surface_to_volume)
    D0a = _real_array("D0 (the free diffusivity)", D0)
    ta = _real_array("t (the diffusion time)", t)
    if np.any(~np.isfinite(sv)) or np.any(sv < 0.0):
        raise ValueError(f"surface_to_volume, the surface-to-volume ratio, is a non-negative finite number, "
                         f"not {surface_to_volume!r}")
    if np.any(~np.isfinite(D0a)) or np.any(D0a <= 0.0):
        raise ValueError(f"D0, the free diffusivity, is a positive finite number, not {D0!r}")
    if np.any(~np.isfinite(ta)) or np.any(ta < 0.0):
        raise ValueError(f"t, the diffusion time, is a non-negative finite number, not {t!r}")
    return 1.0 - (4.0 / (3.0 * dims * np.sqrt(np.pi))) * sv * np.sqrt(D0a * ta)


def _plane_modes_unit(n_max, nr):
    """The unit slab ``x in [0, 1]`` with reflecting walls, gradient along its normal: ``cos(n pi x)`` with
    eigenvalue ``(n pi)^2``, and ``B`` the position operator centred on the slab's midplane -- the same
    convention the cylinder/sphere get for free from their radial coordinate running outward from the pore's
    centre, so ``B[0, 0] == 0`` and a non-refocused waveform carries no spurious global phase."""
    if n_max > nr // 20:
        # Integrate the cosine product exactly when high modes are poorly resolved on the grid.
        n = np.arange(n_max + 1)
        i, j = np.nonzero((n[:, None] + n) % 2)
        scale = np.sqrt(np.where(n == 0, 1.0, 2.0))
        B = np.zeros((len(n), len(n)))
        B[i, j] = -scale[i] * scale[j] * ((np.pi * (i - j)) ** -2 + (np.pi * (i + j)) ** -2)
        return (np.pi * n) ** 2, B
    x = np.linspace(0.0, 1.0, nr)
    xc = x - 0.5
    U = [np.cos(n * np.pi * x) for n in range(n_max + 1)]
    lam = np.asarray([(n * np.pi) ** 2 for n in range(n_max + 1)])
    norm = [np.trapezoid(u * u, x) for u in U]
    N = len(U)
    B = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            B[i, j] = np.trapezoid(U[i] * xc * U[j], x) / np.sqrt(norm[i] * norm[j])
    return lam, B


def _cyl_modes_unit(m_max, n_max, nr, nt):
    """The unit disk ``r in [0, 1]``, gradient across it: states ``(m, n)`` with radial ``J_m(alpha r)`` and
    angular ``cos(m theta)``, orthonormal on ``r dr dtheta``, and ``B`` the operator ``x = r cos theta``."""
    if m_max >= 42 or n_max > nr // 32:
        return _wall_scaled_modes(m_max, n_max, dims=2)
    special = need("scipy.special")
    r = np.linspace(0.0, 1.0, nr)
    states, lam, rnorm, rfun = [], [], [], []
    for m in range(m_max + 1):
        for n, al in enumerate(cylinder_neumann_roots(m, n_max)):
            R = special.jv(m, al * r)
            states.append((m, n)); lam.append(al ** 2)
            rnorm.append(np.trapezoid(R * R * r, r)); rfun.append(R)
    t = np.linspace(0.0, 2 * np.pi, nt)
    ang_norm = [2 * np.pi if m == 0 else np.pi for m in range(m_max + 2)]
    N = len(states)
    B = np.zeros((N, N))
    for i in range(N):
        mi, _ = states[i]
        for j in range(N):
            mj, _ = states[j]
            if abs(mi - mj) != 1:                       # cos t couples only neighbouring angular orders
                continue
            rad = np.trapezoid(rfun[i] * rfun[j] * r * r, r)
            ang = np.trapezoid(np.cos(mi * t) * np.cos(t) * np.cos(mj * t), t)
            B[i, j] = rad * ang / np.sqrt(rnorm[i] * ang_norm[mi] * rnorm[j] * ang_norm[mj])
    return np.asarray(lam), B


#: Gauss-Legendre nodes across the annulus's wall-to-wall interval: its radial integrands are smooth and oscillate at
#: most ``n_max`` times across it, so the rule is exact to rounding (checked against twice the nodes in the tests).
ANNULUS_NODES = 512


@lru_cache(maxsize=None)
def _annulus_modes_unit(ratio, m_max, n_max, nodes):
    """The annulus ``ratio <= r <= 1``, gradient across it: states ``(m, n)`` with radial
    ``J_m(x r) Y_m'(x) - Y_m(x r) J_m'(x)`` (the root ``x`` of :func:`annulus_neumann_roots`; the constant for the
    ground mode) and angular ``cos(m theta)``, orthonormal on ``r dr dtheta``, and ``B`` the operator
    ``x = r cos theta``. ``(lambda_unit, B_unit, beta_unit, U_unit)`` as :func:`_unit_modes`, cached per ratio."""
    special = need("scipy.special")
    t, wq = np.polynomial.legendre.leggauss(int(nodes))
    r = ratio + 0.5 * (1.0 - ratio) * (t + 1.0)
    wr = 0.5 * (1.0 - ratio) * wq
    states, lam, rfun = [], [], []
    for m in range(m_max + 1):
        for n, x in enumerate(annulus_neumann_roots(m, ratio, n_max)):
            if x == 0.0:
                R = np.ones_like(r)
            else:
                R = special.jv(m, x * r) * special.yvp(m, x) - special.yv(m, x * r) * special.jvp(m, x)
            R = R / np.sqrt(np.sum(wr * R * R * r))
            states.append(m); lam.append(x * x); rfun.append(R)
    N = len(states)
    B = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            mi, mj = states[i], states[j]
            if abs(mi - mj) != 1:                       # cos t couples only neighbouring angular orders
                continue
            rad = np.sum(wr * rfun[i] * rfun[j] * r * r)
            # int cos(m t) cos(t) cos((m+1) t) dt = pi/2 (pi when m = 0), over the angular norms 2 pi (m = 0) and pi
            ang = np.pi * (1.0 if min(mi, mj) == 0 else 0.5)
            B[i, j] = rad * ang / np.sqrt((2 * np.pi if mi == 0 else np.pi) * (2 * np.pi if mj == 0 else np.pi))
    lam = np.asarray(lam)
    beta, U = np.linalg.eigh(B)
    return lam, B, beta, U


def _sph_modes_unit(l_max, n_max, nr, nt):
    """The unit ball ``r in [0, 1]``: states ``(l, n)`` with radial ``j_l(beta r)`` and angular ``P_l(cos th)``,
    orthonormal on ``r^2 dr sin th dth dphi``, and ``B`` the operator ``z = r cos th``."""
    if l_max >= 42 or n_max > nr // 32:
        return _wall_scaled_modes(l_max, n_max, dims=3)
    special = need("scipy.special")
    r = np.linspace(0.0, 1.0, nr)
    states, lam, rnorm, rfun = [], [], [], []
    for l in range(l_max + 1):
        for n, be in enumerate(sphere_neumann_roots(l, n_max)):
            R = special.spherical_jn(l, be * r)
            states.append((l, n)); lam.append(be ** 2)
            rnorm.append(np.trapezoid(R * R * r * r, r)); rfun.append(R)
    th = np.linspace(0.0, np.pi, nt)
    ct, st = np.cos(th), np.sin(th)
    P = {l: special.eval_legendre(l, ct) for l in range(l_max + 2)}
    ang_norm = {l: 2 * np.pi * np.trapezoid(P[l] * P[l] * st, th) for l in range(l_max + 2)}
    N = len(states)
    B = np.zeros((N, N))
    for i in range(N):
        li, _ = states[i]
        for j in range(N):
            lj, _ = states[j]
            if abs(li - lj) != 1:
                continue
            rad = np.trapezoid(rfun[i] * rfun[j] * r * r * r, r)
            ang = 2 * np.pi * np.trapezoid(P[li] * ct * P[lj] * st, th)
            B[i, j] = rad * ang / np.sqrt(rnorm[i] * ang_norm[li] * rnorm[j] * ang_norm[lj])
    return np.asarray(lam), B


@lru_cache(maxsize=16)
def _wall_scaled_modes(order_max, n_radial, dims):
    """Evaluate the radial overlaps with the Bessel functions scaled to unit wall magnitude."""
    roots = sphere_neumann_roots if dims == 3 else cylinder_neumann_roots
    lam = np.stack([roots(order, n_radial) ** 2 for order in range(order_max + 1)])
    order = np.arange(order_max + 1)[:, None]
    # After division by the magnitude at the wall, the radial norm squared is
    # (1 - l(l+d-2)/lambda)/2. The wall signs alternate in radial order.
    denominator = lam.copy()
    denominator[0, 0] = 1.0  # handle the constant mode separately
    norm = (1 - order * (order + dims - 2) / denominator) / 2
    norm[0, 0] = 1 / dims
    wall = (-1.0) ** np.arange(n_radial) / np.sqrt(norm)
    B = np.zeros((lam.size, lam.size))
    for l in range(order_max):
        a, b = lam[l, :, None], lam[l + 1, None, :]
        # Integrate the adjacent-order product using the Bessel recurrences and Neumann
        # conditions. The unscaled wall factors cancel against the two mode norms.
        radial = wall[l, :, None] * wall[l + 1, None, :] * (a + b - 2 * l * (l + dims - 1)) / (b - a) ** 2
        angular = ((l + 1) / np.sqrt((2 * l + 1) * (2 * l + 3)) if dims == 3
                   else 1 / np.sqrt(2) if l == 0 else 0.5)
        i, j = slice(l * n_radial, (l + 1) * n_radial), slice((l + 1) * n_radial, (l + 2) * n_radial)
        B[i, j], B[j, i] = angular * radial, angular * radial.T
    return lam.ravel(), B


@lru_cache(maxsize=16)
def _unit_modes(shape, n_modes, radial_nodes, angular_nodes):
    """``(lambda_unit, B_unit, beta_unit, U_unit)`` on the UNIT geometry (radius/thickness 1), cached per
    ``(shape, n_modes, radial_nodes, angular_nodes)`` -- computed once however many pore SIZES are evaluated,
    since a pore of size ``a`` scales as ``lambda = lambda_unit / a**2``, ``B = a * B_unit`` (eigenvectors of
    ``B`` are unchanged by the positive scalar ``a``, so ``beta = a * beta_unit``, ``U = U_unit``)."""
    if shape == "plane":
        if not isinstance(n_modes, (int, np.integer)):
            raise ValueError(f"a plane has one mode index: n_modes is the count of cosine modes (an int), not {n_modes!r}")
        lam, B = _plane_modes_unit(int(n_modes), radial_nodes)
    elif shape in ("cylinder", "sphere"):
        if isinstance(n_modes, (int, np.integer)) or len(n_modes) != 2:
            raise ValueError(f"a {shape} has an angular and a radial mode index: n_modes is the pair (angular, radial), not {n_modes!r}")
        m_max, n_max = (int(x) for x in n_modes)
        if shape == "cylinder":
            lam, B = _cyl_modes_unit(m_max, n_max, radial_nodes, angular_nodes)
        else:
            lam, B = _sph_modes_unit(m_max, n_max, radial_nodes, angular_nodes)
    else:
        raise ValueError(f"a closed form is known for a plane, a cylinder and a sphere, not {shape!r}")
    if not np.all(np.isfinite(B)) or not np.all(np.isfinite(lam)):
        raise ValueError(f"n_modes={n_modes!r} produced a nonfinite {shape} mode matrix")
    beta, U = np.linalg.eigh(B)
    return lam, B, beta, U


ECHO_RTOL = 1e-6
"""The axial moment an infinite tube's waveform may leave at its end, relative to ``int |G_z| dt``, taken as the
rounding of an echo: a waveform stored in float32 leaves at most ``2^-24`` of it."""


def _runs(g, breaks=()):
    """A per-step amplitude array as ``[(amplitude, n_steps)]``: what makes a piecewise-constant waveform cost
    a handful of matrix exponentials rather than one per step. ``g`` is ``(n_t,)``, an amplitude being a float, or
    ``(n_t, n_axes)``, an amplitude being the tuple of its axes; a run also ends before each step index of
    ``breaks``."""
    g = np.asarray(g)
    rows = g if g.ndim == 2 else g[:, None]
    starts = np.flatnonzero(np.any(rows[1:] != rows[:-1], axis=1)) + 1
    starts = np.union1d(starts, [int(k) for k in breaks if 0 < int(k) < len(g)]).astype(int)
    bounds = np.concatenate([[0], starts, [len(g)]])
    first = [tuple(float(v) for v in rows[a]) for a in bounds[:-1]]
    return [(amp if g.ndim == 2 else amp[0], int(b - a)) for amp, a, b in zip(first, bounds[:-1], bounds[1:])]


def _refocus_steps(refocus, n_t):
    """The step indices of the ideal 180s as a set, each ``0 <= k <= n_t`` (a 180 acts before step ``k``; ``n_t``
    is after the last step), strictly increasing."""
    steps = [int(k) for k in refocus]
    if any(k != float(r) for k, r in zip(steps, refocus)):
        raise ValueError(f"refocus holds step indices (integers), not {tuple(refocus)!r}")
    if any(k < 0 or k > n_t for k in steps) or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError(f"refocus holds strictly increasing step indices in [0, {n_t}], not {tuple(refocus)!r}")
    return set(steps)


def _generator(D, lam, B, amp):
    """``D Lambda + i gamma (g . B)`` of a run of the amplitude ``amp`` (one entry per axis of the stack ``B``)."""
    H = D * np.diag(lam) + 1j * GAMMA * amp[0] * B[0]
    for a, B_axis in zip(amp[1:], B[1:]):
        H = H + 1j * GAMMA * a * B_axis
    return H


def _echo(lam, D, B, g, dt, *, refocus=(), max_exact_runs=None, eig=None, reuse_steps=False):
    """The echo of a pore's mode coefficients under a piecewise-constant gradient: the ground (uniform) mode's
    coefficient after the ordered propagation from it.

    ``lam`` (N,) are the eigenvalues (1/m^2), ``B`` (n_axes, N, N) the Hermitian position matrices (m) of the
    gradient's axes, ``g`` (n_t, n_axes) the amplitudes (T/m) per step of ``dt`` (s). A run of constant amplitude
    advances the coefficients by ``exp(-tau (D Lambda + i gamma g . B))``, one matrix exponential per distinct run
    (a zero run is the diagonal decay). An ideal 180 before step ``k`` (``k`` in ``refocus``) conjugates the
    magnetisation, ``c -> conj(c)`` in a real eigenbasis; since the start is real, the conjugation passes onto the
    product accumulated so far. Beyond ``max_exact_runs`` runs (``None``: no ceiling) a single axis takes its steps from
    a table in the amplitude (:func:`_dense_steps`), or, in a basis too large for one, the refined split with the
    eigendecomposition ``eig = (beta, U)`` of ``B[0]`` (:func:`_refined_strang`). With ``reuse_steps``, propagate the
    ground mode directly, taking powers of a common propagator when an amplitude recurs with different run lengths.
    """
    g = np.asarray(g, np.float64)
    flips = _refocus_steps(refocus, len(g))
    if max_exact_runs is not None and len(_runs(g, flips)) > max_exact_runs:
        beta, U = eig
        reach = _reach(np.abs(g).max(), dt, np.abs(beta).max())
        if _table_fits(len(lam), reach):
            return _dense_steps(lam, D, B[0], g[:, 0], float(dt), flips, reach)
        return _refined_strang(lam, D, beta, U, g[:, 0], float(dt), flips)
    M = _propagator(lam, D, B, g, dt, refocus=refocus, reuse_steps=reuse_steps)
    return complex(M[0] if reuse_steps else M[0, 0])


def _propagator(lam, D, B, g, dt, *, refocus=(), reuse_steps=False):
    """The ordered product of the run propagators of :func:`_echo`: the matrix (N, N) taking the mode coefficients
    before the waveform to those after it (with ``reuse_steps``, the ground mode's column, shape (N,))."""
    g = np.asarray(g, np.float64)
    flips = _refocus_steps(refocus, len(g))
    runs = _runs(g, flips)
    expm = need("scipy.linalg").expm
    if reuse_steps:
        M = np.zeros(len(lam), dtype=complex)
        M[0] = 1.0
        pending = Counter(amp for amp, _ in runs)
        steps: dict[tuple[float, ...], int] = {}
        for amp, ns in runs:
            steps[amp] = gcd(steps[amp], ns) if amp in steps else ns
    else:
        M = np.eye(len(lam), dtype=complex)
    cache = {}
    k = 0
    for amp, ns in runs:
        if k in flips:
            M = M.conj()
        k += ns
        if not reuse_steps and not any(amp):
            tau = ns * float(dt)
            M = np.exp(-tau * D * lam)[:, None] * M
            continue
        block = steps[amp] if reuse_steps else ns
        tau = block * float(dt)
        key = (amp if reuse_steps else tuple(round(a, 18) for a in amp), block)
        if key not in cache:
            cache[key] = expm(-tau * _generator(D, lam, B, amp)) if any(amp) else np.exp(-tau * D * lam)
        P = cache[key]
        repeats = ns // block
        if P.ndim == 1:
            M = P ** repeats * M
        elif repeats == 1:
            M = P @ M
        else:
            M = np.linalg.matrix_power(P, repeats) @ M
        if reuse_steps:
            pending[amp] -= 1
            if pending[amp] == 0:
                del cache[key]
    if k in flips:
        M = M.conj()
    return M


def _reach(peak, dt, extent):
    """The largest phase (rad) one step winds: the gradient's ``peak`` (T/m) over ``dt`` at the ``extent`` (m) of the pore."""
    return GAMMA * float(peak) * float(dt) * float(extent)


@lru_cache(maxsize=256)
def _table_nodes(reach):
    """How many Chebyshev nodes give the step's exponential at every amplitude within the ``reach`` to ``_TABLE_ERROR``
    in the spectral norm, or ``None`` above ``_MAX_TABLE_NODES``.

    ``P(a) = exp(-dt (D Lambda + i a B))`` is entire in ``a`` and, the diffusion only damping, ``|P(a)| <= exp(dt |Im a| |B|)``.
    On the ellipse of parameter ``rho`` round the amplitudes that is at most ``exp(reach (rho - 1/rho) / 2)``, and interpolation
    at ``n`` Chebyshev nodes errs by at most ``4 / (rho - 1)`` times that over ``rho^(n - 1)``, for every ``rho > 1`` (Trefethen,
    Approximation Theory and Approximation Practice, theorem 8.2). The bound holds whatever the pore's size: no step is too
    long for it."""
    rho = np.exp(np.linspace(0.01, 12.0, 1200))
    for n in range(4, _MAX_TABLE_NODES + 1, 2):
        log_bound = np.log(4.0) - np.log(rho - 1.0) + 0.5 * reach * (rho - 1.0 / rho) - (n - 1) * np.log(rho)
        if log_bound.min() <= np.log(_TABLE_ERROR):
            return n
    return None


def _table_fits(states, reach):
    nodes = _table_nodes(float(reach))
    return nodes is not None and nodes // 2 * float(states) ** 3 <= _MAX_TABLE_WORK


def _dense_steps(lam, D, B, g, dt, flips, reach):
    """The echo of a waveform whose amplitude changes at almost every step, step by step with the step's own exponential,
    read from its Chebyshev series in the amplitude. ``P(-a)`` is the conjugate of ``P(a)`` (``Lambda`` and ``B`` are real), so
    half the nodes are computed, and the even coefficients are real, the odd ones imaginary."""
    expm = need("scipy.linalg").expm
    n, peak = _table_nodes(float(reach)), float(np.abs(g).max())
    theta = np.pi * (np.arange(n) + 0.5) / n
    half = theta[:n // 2]
    P = np.stack([expm(-dt * _generator(D, lam, B[None], (peak * np.cos(t),))) for t in half])
    order = np.arange(n)
    weight = (4.0 / n) * np.cos(np.outer(order, half))
    weight[0] *= 0.5
    series = np.where((order % 2 == 0)[:, None], np.tensordot(weight, P.real, 1).reshape(n, -1),
                      np.tensordot(weight, P.imag, 1).reshape(n, -1))
    even, odd = series[0::2], series[1::2]
    T = np.cos(np.outer(np.arccos(np.clip(g / peak, -1.0, 1.0)), order))
    rest = np.exp(-dt * D * lam)
    N = len(lam)
    c = np.zeros(N, complex)
    c[0] = 1.0
    for k, gk in enumerate(g):
        if k in flips:
            c = c.conj()
        if gk == 0.0:
            c = rest * c
        else:
            c = ((T[k, 0::2] @ even).reshape(N, N) + 1j * (T[k, 1::2] @ odd).reshape(N, N)) @ c
    if len(g) in flips:
        c = c.conj()
    return complex(c[0])


def _refined_strang(lam, D, beta, U, g, dt, flips):
    """The split of :func:`_strang` with its step halved until that moves the loss ``1 - |S|`` by less than
    ``_SPLIT_LOSS_TOL`` of it. A pore that water crosses within one step loses many times too much in a split step, though its
    signal looks right: refused by name where the halvings do not settle it."""
    value = _strang(lam, D, beta, U, g, dt, flips)
    for halving in range(1, _MAX_SPLIT_HALVINGS + 1):
        parts = 2 ** halving
        finer = _strang(lam, D, beta, U, np.repeat(g, parts), dt / parts, {k * parts for k in flips})
        moved = abs(abs(finer) - abs(value))
        if moved <= _SPLIT_LOSS_TOL * abs(1.0 - abs(finer)) or moved <= 1e-13:
            return finer
        value = finer
    raise ValueError(f"split_not_converged: {len(lam)} modes are too many for the exact steps of a waveform that changes at "
                     f"almost every one, and splitting each into {2 ** _MAX_SPLIT_HALVINGS} still moves the loss by "
                     f"{moved / abs(1.0 - abs(finer)):.2g} of it: give fewer modes (n_modes=) or a waveform of shorter steps")


def _strang(lam, D, beta, U, g, dt, flips):
    """One Strang split of :func:`_echo` along one axis: half a step of decay, the precession in the eigenbasis
    ``B = U diag(beta) U^T``, half a step of decay, per step; the 180s of ``flips`` conjugate the coefficients."""
    half = np.exp(-0.5 * dt * D * lam)
    c = np.zeros(len(lam), complex)
    c[0] = 1.0
    for k, gk in enumerate(g):
        if k in flips:
            c = c.conj()
        c = half * c
        if gk != 0.0:
            c = U @ (np.exp(-1j * GAMMA * gk * dt * beta) * (U.T @ c))
        c = half * c
    if len(g) in flips:
        c = c.conj()
    return complex(c[0])


#: the series truncation when none is given: the cosine count for the plane, the (angular, radial) pair for the
#: round pores
DEFAULT_MODES: dict[str, int | tuple[int, int]] = {"plane": 24, "cylinder": (24, 18), "sphere": (24, 18)}

#: Historical fixed truncations of the completed bases, retained for reproducibility.
VECTOR_DEFAULT_MODES = {"cylinder": (12, 6), "sphere": (6, 5)}

#: The rule of :func:`required_modes`: ``angular = ceil(_ANGULAR_SLOPE x + _ANGULAR_OFFSET)`` and
#: ``radial = ceil(_RADIAL_SLOPE x)``, with ``x = R / l_G`` the pore radius over the dephasing length. Fitted to
#: the converged signals of the two-lobe waveform of the docstring of :func:`required_modes`.
_ANGULAR_SLOPE, _ANGULAR_OFFSET, _RADIAL_SLOPE = 1.4, 0.6, 1.3

#: Memory bound for dense projected propagation (dense operators grow with the square of the state count).
_MAX_DEFAULT_STATES = 3000
# Work ceilings apply to each solve, including the comparison solve. Sparse
# work counts complex multiply-adds, dense work counts cubed states per exponential.
_MAX_MODE_WORK = 8e9
_MAX_SPARSE_WORK = 24e9
_MAX_SPARSE_STATES = 16000
_MAX_SPARSE_RADIAL_STATES = 240000
_WARN_SECONDS = 10
#: A calculation that takes under :data:`_WARN_SECONDS` even at this many seconds per cubed state of a dense complex
#: matrix exponential (ten times slower than one thread of a current laptop) cannot warrant a warning, so the
#: machine is not timed for it.
_SLOWEST_SECONDS_PER_CUBE = 1e-7
_PROBE_STATES = 128


class MatrixPore:
    """The closed form of one pore: ``MatrixPore(shape, size_m, D).signal(g, dt)``.

    ``shape`` is ``"plane"``, ``"cylinder"`` or ``"sphere"``; ``size_m`` the plate separation (plane) or the
    diameter (cylinder, sphere); ``n_modes`` the truncation of the series -- the count of cosine modes (an int)
    for the plane, whose eigenfunctions carry one index, and the ``(angular, radial)`` pair for the cylinder and
    the sphere. With no pair, :meth:`signal` selects and checks modes for the waveform. The basis attributes
    ``lam`` and ``B`` use :data:`DEFAULT_MODES` when inspected without a supplied truncation.
    """

    def __init__(self, shape, size_m, D, *, n_modes=None):
        self.shape, self.D, self.size = str(shape), float(D), float(size_m)
        if self.shape not in DEFAULT_MODES:
            raise ValueError(f"a closed form is known for a plane, a cylinder and a sphere, not {shape!r}")
        self._adaptive = n_modes is None and self.shape != "plane"
        key = DEFAULT_MODES[self.shape] if n_modes is None else n_modes
        self._key = int(key) if isinstance(key, (int, np.integer)) else tuple(int(x) for x in key)
        if self._adaptive:
            need("scipy.special")
        else:
            _ = self._basis

    @cached_property
    def _basis(self):
        lam, B, beta, U = _unit_modes(self.shape, self._key, RADIAL_NODES, ANGULAR_NODES)
        a = self.size if self.shape == "plane" else 0.5 * self.size
        return lam / a ** 2, a * B, a * beta, U

    @cached_property
    def lam(self):
        return self._basis[0]

    @cached_property
    def B(self):
        return self._basis[1]

    @cached_property
    def _beta(self):
        return self._basis[2]

    @cached_property
    def _U(self):
        return self._basis[3]

    def signal(self, g_axis, dt, *, refocus=(), target_error=1e-4, return_info=False):
        """``S`` for the per-step gradient amplitudes ``g_axis`` (T/m along the measured axis) at step ``dt``.

        Exact for a piecewise-constant waveform: one matrix exponential per run of constant amplitude, a
        zero-amplitude run being pure mode decay and therefore diagonal -- so the cost is ``len(_runs(g))``,
        not the number of distinct amplitudes, and a slew-limited waveform (many amplitudes, few runs) stays
        on this path. A genuinely dense waveform (an OGSE cosine, amplitude changing almost every sample) takes the
        same exponentials from a table in the amplitude, exact to rounding whatever the pore's size and the step (some
        1e-11 of the signal over a thousand steps: a loss below 1e-8 is not resolved on either path); only
        a basis of several hundred modes is split in time, refined until the loss stands still or refused by name.

        ``g_axis`` is the effective waveform (the sign of each lobe after a refocusing pulse folded in), or the
        waveform as played with ``refocus`` the step indices before which an ideal 180 conjugates the
        magnetisation; the two give complex-conjugate echoes after an odd number of 180s, the same magnitude.
        For cylinders and spheres, ``return_info=True`` gives the measured truncation alongside the echo.
        Fixed bases are propagated directly when mode information is omitted.
        """
        g = np.asarray(g_axis, np.float64)
        adaptive = getattr(self, "_adaptive", False)
        if adaptive or (return_info and self.shape in VECTOR_DEFAULT_MODES):
            flips = sorted(_refocus_steps(refocus, len(g)))
            sign = np.ones(len(g))
            sign[[k for k in flips if k < len(g)]] = -1
            modes = None if adaptive else self._key
            value, info = _projected(self.shape, g, dt, self.D, self.size, modes, target_error,
                                     refocus=flips, effective=g * np.cumprod(sign))
            return (complex(value), info) if return_info else complex(value)
        value = _echo(self.lam, self.D, self.B[None], g[:, None], dt, refocus=refocus,
                      max_exact_runs=_MAX_EXACT_RUNS, eig=(self._beta, self._U))
        return (value, None) if return_info else value


    def steady_state(self, waveform, dt, TR, flip_deg, T1, T2, phase_deg=0.0, *, target_error=1e-6,
                     n_winding=24, winding_tol=1e-6):
        """The periodic steady state of diffusion-weighted SSFP for water that cannot leave this pore: a
        :class:`PoreSteadyState` whose ``signal`` is the complex transverse magnetisation of the pore's mean at
        the END of a repetition (after the interval, before the next pulse), the quantity of
        :func:`dmipy_analytic.epg.steady_state`. Units SI (T/m, s, m^2/s), flip and phase in degrees.

        **One repetition.** A pulse (``flip_deg``, ``phase_deg``), then an interval of length ``TR`` that holds
        the gradient ``waveform`` from its start and rests for the remainder. ``waveform`` is the per-step
        amplitudes along the measured axis (T/m, steps of ``dt``), or a tuple ``(G, tau)``: the constant
        amplitude ``G`` for the time ``tau`` (a whole number of ``dt``). Configuration states serve free water
        only, their factor for diffusion being Gaussian; here the pore's modes carry three vectors per mode: the
        transverse magnetisation ``M+``, its conjugate partner and ``Mz``. The pulse mixes the three, mode by mode
        (:func:`dmipy_analytic.epg.rf_operator`); over the interval ``M+`` is multiplied by the pore's
        propagator of :meth:`signal` and ``exp(-TR/T2)``, the partner by the conjugate, ``Mz`` by
        ``exp(-D lam TR - TR/T1)`` and regrows toward equilibrium in the uniform mode alone. One repetition is
        the affine map ``x -> A x + b`` and the steady state is ``(1 - A)^-1 b``: one linear solve, with no
        repetition until it settles.

        **The trap: the pore stands somewhere in the voxel.** The gradient's net area winds a phase across the
        voxel, and a pore at another place gains a different phase in every repetition. Solving for one pore at
        the origin leaves that phase out and gives the wrong answer (a much larger signal for a gradient of a
        few cycles per voxel). The voxel's mean is the mean over ``theta`` when ``M+`` gains ``exp(i theta)`` in
        every repetition, ``theta`` evenly spaced over a circle: ``n_winding`` solves, 24 by default. For a
        waveform without net area ``theta`` is zero and one solve is exact. The share of the signal that
        harmonics of the circle too high for ``n_winding`` would alias in is measured and reported as
        ``winding_truncation``; above ``winding_tol`` it raises ``ValueError``, never silently.

        **Modes.** Chosen and checked by the pore's own rule (:func:`matrix_restricted_signal`): a pair or
        count is refined until a larger basis changes the signal by less than ``target_error`` (absolute,
        in the magnitude); a fixed ``n_modes`` of the pore is used as given and warns above the target. The
        measurement is on the result as ``mode_info`` (``None`` for the plane, whose cosines are not refined).
        """
        problem = _ssfp_problem(self, waveform, dt, TR, flip_deg, T1, T2, phase_deg, n_winding)
        info, pore = _checked_ssfp(self, problem, target_error, lambda m: _ssfp_solve(m, problem)[0])
        signal, theta, winding, mz = _ssfp_solve(pore, problem)
        _check_winding(winding, winding_tol)
        return PoreSteadyState(complex(signal), info, len(theta), float(winding), float(target_error), mz)

    def periods(self, waveform, dt, TR, flip_deg, T1, T2, phase_deg=0.0, *, n_periods, n_modes=None,
                n_winding=24):
        """The complex echo at the end of each of the first ``n_periods`` repetitions, from the equilibrium
        (``Mz`` = 1, no transverse magnetisation) before the first pulse: the way to the steady state of
        :meth:`steady_state`, with the same arguments and the same mean over the voxel. ``n_modes`` is this pore's
        own basis unless a pair (a count for the plane) is given here; it is not refined."""
        problem = _ssfp_problem(self, waveform, dt, TR, flip_deg, T1, T2, phase_deg, n_winding)
        pore = self if n_modes is None and not self._adaptive else MatrixPore(
            self.shape, self.size, self.D, n_modes=n_modes if n_modes is not None else _ssfp_seed(self, problem))
        count = int(n_periods)
        if count < 1 or count != n_periods:
            raise ValueError(f"n_periods is a positive integer, not {n_periods!r}")
        return _ssfp_echoes(pore, problem, count)


#: the series truncation of the annulus when none is given, the (angular, radial) pair: its radial modes decay at
#: ``(n pi / (1 - ratio))^2`` against the angular ``m^2``, so few are needed beside the angular orders
ANNULUS_DEFAULT_MODES = (24, 8)


class AnnulusPore(MatrixPore):
    """The closed form of the annulus between two coaxial circles, the wall of a hollow cylinder filled with water:
    ``AnnulusPore(outer_diameter_m, inner_diameter_m, D).signal(g, dt)``.

    The pore's Laplacian with reflecting walls on both circles has the modes ``R_mn(r) cos(m theta)``, ``R_mn`` the
    cross product of :func:`annulus_neumann_roots` (the Bessel functions of both kinds, since the axis is not in the
    pore), and the gradient along one fixed direction across the axis couples the angular orders ``m`` and
    ``m +/- 1`` through ``x = r cos theta``; the propagation is :class:`MatrixPore`'s (its :meth:`signal`). The disk
    is the limit of a vanishing inner diameter, the circle of :class:`PeriodicPore` (water on one cylindrical
    surface) the limit of a vanishing thickness.

    ``n_modes`` is the ``(angular, radial)`` truncation, :data:`ANNULUS_DEFAULT_MODES` when not given: the only
    approximation besides the quadrature (:data:`ANNULUS_NODES`). The unit modes are computed once per ratio of the
    diameters and order, and a pore of outer radius ``a`` reads ``lambda = lambda_unit / a^2``, ``B = a B_unit``.
    Assumes impermeable walls without surface relaxivity, a uniform start, one free diffusivity and a gradient along a
    fixed direction perpendicular to the axis, given as its amplitude per step. Source: the eigenfunctions of the
    annulus (Carslaw HS, Jaeger JC (1959), Conduction of Heat in Solids, 2nd ed., Sec. 13.5) in the matrix formalism
    of Callaghan PT (1997), J. Magn. Reson. 129:74-84.
    """

    def __init__(self, outer_diameter_m, inner_diameter_m, D, *, n_modes=None):
        outer, inner = float(outer_diameter_m), float(inner_diameter_m)
        if not 0.0 < inner < outer:
            raise ValueError(f"an annulus has 0 < inner diameter < outer diameter, not inner={inner_diameter_m!r}, "
                             f"outer={outer_diameter_m!r}")
        m_max, n_max = (int(x) for x in (ANNULUS_DEFAULT_MODES if n_modes is None else n_modes))
        self.shape, self.D, self.size, self.inner = "annulus", float(D), outer, inner
        lam_unit, B_unit, beta_unit, U_unit = _annulus_modes_unit(inner / outer, m_max, n_max, ANNULUS_NODES)
        a = 0.5 * outer
        self.lam = lam_unit / a ** 2
        self.B = a * B_unit
        self._beta = a * beta_unit
        self._U = U_unit


def _position_matrix(f_hat, n_modes):
    """The matrix of multiplication by a real periodic coordinate ``f(s)`` in the real Fourier basis of
    :class:`PeriodicPore`, from its Fourier coefficients ``f_hat[n] = (1/P) int f(s) exp(-2 pi i n s/P) ds``,
    ``n = 0 .. 2 n_modes``.

    With ``a_n = Re f_hat[n]``, ``b_n = -Im f_hat[n]`` (``b_{-n} = -b_n``) and the basis ``1, sqrt2 cos(k alpha),
    sqrt2 sin(k alpha)``, ``alpha = 2 pi s/P``, the entries are ``<1|f|1> = a_0``, ``<1|f|c_k> = sqrt2 a_k``,
    ``<1|f|s_k> = sqrt2 b_k``, ``<c_j|f|c_k> = a_|j-k| + a_{j+k}``, ``<s_j|f|s_k> = a_|j-k| - a_{j+k}`` and
    ``<c_j|f|s_k> = b_{k+j} + b_{k-j}``: a Toeplitz-plus-Hankel matrix of the coefficients."""
    M = int(n_modes)
    a, b = f_hat.real, -f_hat.imag
    B = np.zeros((2 * M + 1, 2 * M + 1))
    B[0, 0] = a[0]
    if M == 0:
        return B
    k = np.arange(1, M + 1)
    cos, sin = 2 * k - 1, 2 * k
    B[0, cos] = B[cos, 0] = np.sqrt(2.0) * a[k]
    B[0, sin] = B[sin, 0] = np.sqrt(2.0) * b[k]
    j, kk = np.meshgrid(k, k, indexing="ij")
    B[np.ix_(cos, cos)] = a[np.abs(j - kk)] + a[j + kk]
    B[np.ix_(sin, sin)] = a[np.abs(j - kk)] - a[j + kk]
    cross = b[j + kk] + np.sign(kk - j) * b[np.abs(kk - j)]
    B[np.ix_(cos, sin)] = cross
    B[np.ix_(sin, cos)] = cross.T
    return B


def polygon_fourier(outline_m, n_max):
    """The closed polygon through the points ``outline_m`` (n, 2), walked at unit speed: its perimeter ``P`` (m) and
    the Fourier coefficients in arc length of its two coordinates, shape (2, n_max + 1),
    ``C_hat[:, n] = (1/P) int_0^P C(s) exp(-2 pi i n s/P) ds``.

    The points are the vertices in order around the outline; the closing edge from the last point back to the
    first is implied. The coordinates are piecewise linear in ``s``, so their coefficients are exact: with the
    slope ``m_j`` of the edge leaving vertex ``j`` (at arc length ``s_j``) and ``omega = 2 pi n/P``, integrating
    by parts twice gives ``C_hat[n] = -(1/(P omega^2)) sum_j (m_j - m_{j-1}) exp(-i omega s_j)`` for ``n >= 1``,
    and the mean ``C_hat[0]`` is the edges' midpoints weighted by their lengths. A polygon's coefficients fall as
    ``1/n^2``, a corner's turn being a jump of the slope."""
    V = np.asarray(outline_m, np.float64)
    if V.ndim != 2 or V.shape[1] != 2 or len(V) < 3 or not np.all(np.isfinite(V)):
        raise ValueError(f"an outline is three or more finite points (n, 2) in metres, not an array of shape {V.shape}")
    edge = np.roll(V, -1, axis=0) - V
    length = np.hypot(edge[:, 0], edge[:, 1])
    if np.any(length == 0.0):
        raise ValueError("the outline's consecutive points are distinct (the closing edge back to the first point "
                         "is implied: do not repeat it)")
    P = float(length.sum())
    s = np.concatenate([[0.0], np.cumsum(length)[:-1]])
    slope = edge / length[:, None]
    kink = slope - np.roll(slope, 1, axis=0)
    C_hat = np.zeros((2, int(n_max) + 1), complex)
    C_hat[:, 0] = (length[:, None] * (V + 0.5 * edge)).sum(axis=0) / P
    if n_max >= 1:
        omega = 2.0 * np.pi * np.arange(1, int(n_max) + 1) / P
        C_hat[:, 1:] = -(np.exp(-1j * np.outer(omega, s)) @ kink).T / (P * omega ** 2)
    return P, C_hat


class PeriodicPore:
    """The closed curve walked along its arc length, the periodic pore of the matrix method:
    ``PeriodicPore.circle(diameter_m, D, n_modes=M)`` or ``PeriodicPore.polygon(outline_m, D, n_modes=M)``, then
    ``.signal(g, dt)``.

    A walker on a closed curve ``C(s) = (x(s), y(s))`` of perimeter ``P``, ``s`` its arc length, diffuses along
    ``s`` with the diffusivity ``D``: Brownian motion on the circle of length ``P``, whatever the curve's shape. The
    Laplacian ``-d^2/ds^2`` has the real Fourier modes ``1, sqrt2 cos(2 pi k s/P), sqrt2 sin(2 pi k s/P)``
    (``k = 1 .. M``, interleaved, orthonormal in the mean over the curve) with the eigenvalues ``(2 pi k/P)^2``
    (``lam``), and a gradient ``(g_x, g_y)`` in the curve's plane couples them through the position, the matrices
    ``B = (B_x, B_y)`` of multiplication by ``x(s)`` and ``y(s)``: the Fourier coefficients of the coordinates
    (:func:`_position_matrix`). The circle of radius ``R`` has ``x_hat[1] = R/2``, ``y_hat[1] = -i R/2`` and no
    other coefficient, so ``B`` couples the order ``k`` to ``k +/- 1`` by ``R/2`` (Canales-Rodriguez et al. 2026,
    Phys. Med. Biol. 71:215006, Eq. 17, in the complex basis ``e^{i k theta}``); a polygon's are exact
    (:func:`polygon_fourier`).

    The order ``M`` (``n_modes``, ``2 M + 1`` modes) is the only approximation; the coordinates are the curve's as
    given (the circle is centred on the origin). The matrices are small, so :meth:`signal` is the exact product for
    every piecewise-constant waveform, without a Strang split.
    """

    def __init__(self, perimeter_m, C_hat, D, *, n_modes):
        M = int(n_modes)
        C_hat = np.asarray(C_hat, complex)
        if M < 0 or C_hat.ndim != 2 or C_hat.shape[0] != 2 or C_hat.shape[1] < 2 * M + 1:
            raise ValueError(f"a periodic pore of order {n_modes} needs the coefficients (2, >= {2 * M + 1}) of its "
                             f"two coordinates, not an array of shape {C_hat.shape}")
        self.perimeter, self.D, self.n_modes = float(perimeter_m), float(D), M
        order = np.concatenate([[0], np.repeat(np.arange(1, M + 1), 2)])
        self.lam = (2.0 * np.pi * order / self.perimeter) ** 2
        self.B = np.stack([_position_matrix(C_hat[0, :2 * M + 1], M), _position_matrix(C_hat[1, :2 * M + 1], M)])

    @classmethod
    def circle(cls, diameter_m, D, *, n_modes):
        """The circle of diameter ``diameter_m`` (m) centred on the origin."""
        R = 0.5 * float(diameter_m)
        C_hat = np.zeros((2, 2 * int(n_modes) + 1), complex)
        if n_modes >= 1:
            C_hat[0, 1], C_hat[1, 1] = 0.5 * R, -0.5j * R
        return cls(np.pi * float(diameter_m), C_hat, D, n_modes=n_modes)

    @classmethod
    def polygon(cls, outline_m, D, *, n_modes):
        """The closed polygon through the points ``outline_m`` (n, 2) in metres (:func:`polygon_fourier`)."""
        P, C_hat = polygon_fourier(outline_m, 2 * int(n_modes))
        return cls(P, C_hat, D, n_modes=n_modes)

    def signal(self, g, dt, *, refocus=()):
        """The complex echo for the per-step gradient ``g`` (n_t, 2) in the curve's plane (T/m) at step ``dt``
        (s): the ordered product of one matrix exponential per run of constant gradient, exact for a
        piecewise-constant waveform. ``g`` is the effective waveform, or the waveform as played with ``refocus``
        the step indices before which an ideal 180 conjugates the magnetisation (see :meth:`MatrixPore.signal`)."""
        g = np.asarray(g, np.float64)
        if g.ndim != 2 or g.shape[1] != 2:
            raise ValueError(f"the gradient in the curve's plane is (n_t, 2), not an array of shape {g.shape}")
        return _echo(self.lam, self.D, self.B, g, dt, refocus=refocus)


def _cylinder_basis(pore, n_modes):
    """The cylinder's completed basis: ``(lam, B, rot)`` with ``B`` the position matrix along the first gradient axis
    and ``rot(psi)`` the rotation of the mode space (``J_m cos(m theta)`` and ``J_m sin(m theta)`` turned by
    ``m psi``)."""
    m_max, n_max = n_modes
    m = np.repeat(np.arange(m_max + 1), n_max)                  # the angular order of each cosine state
    sin = np.flatnonzero(m >= 1)                                # the sine partners: every state but those of m = 0
    n_c, n_s = len(m), len(sin)
    lam = np.concatenate([pore.lam, pore.lam[sin]])
    B = np.zeros((n_c + n_s, n_c + n_s))
    B[:n_c, :n_c] = pore.B                                      # x = r cos(theta) among the cosines
    B[n_c:, n_c:] = pore.B[np.ix_(sin, sin)]                    # and among the sines: the same, but for m = 0

    def rot(psi):
        c, s = np.cos(m * psi), np.sin(m * psi)
        R = np.zeros_like(B)
        R[np.arange(n_c), np.arange(n_c)] = c
        R[n_c + np.arange(n_s), n_c + np.arange(n_s)] = c[sin]
        R[n_c + np.arange(n_s), sin] = s[sin]                   # cos -> sin
        R[sin, n_c + np.arange(n_s)] = -s[sin]
        return R

    return lam, B, rot


def _sphere_basis(pore, n_modes):
    """The ball's completed basis ``(l, n, m)`` (``m = -l .. l``, ordered by ``l``, ``n``, ``m``; the ground mode
    first): ``(lam, B, rot)``, ``B`` the position matrix along ``z`` and ``rot(psi)`` the rotation about ``y`` by ``psi``
    (the Wigner matrices ``exp(-i psi J_y)``, real)."""
    l_max, n_max = n_modes
    ls = np.repeat(np.arange(l_max + 1), n_max)                 # the (l, n) state of the plain basis, l-major
    ns = np.tile(np.arange(n_max), l_max + 1)
    # sphere_neumann_roots(0, n) holds the constant mode at 0: the plain basis's first state is (0, 0)
    index = {}
    lam: list[float] = []
    for s, (l, n) in enumerate(zip(ls, ns)):
        for m in range(-l, l + 1):
            index[(l, n, m)] = len(lam)
            lam.append(pore.lam[s])
    N = len(lam)
    B = np.zeros((N, N))
    plain = {(l, n): s for s, (l, n) in enumerate(zip(ls, ns))}
    for (l, n, m), i in index.items():
        for n2 in range(n_max):
            j = index.get((l + 1, n2, m))
            if j is None:
                continue
            b = pore.B[plain[(l, n)], plain[(l + 1, n2)]] * np.sqrt((l + 1.0) ** 2 - m ** 2) / (l + 1.0)
            B[i, j] = B[j, i] = b
    # the (l, n) blocks of the rotation
    jy = {}
    for l in range(l_max + 1):
        mm = np.arange(-l, l + 1)
        up = np.sqrt(l * (l + 1.0) - mm[:-1] * (mm[:-1] + 1.0))
        jp = np.diag(up, -1)                                    # J_+ |m> = sqrt(l(l+1) - m(m+1)) |m+1>
        jy[l] = (jp - jp.T) / (2j)
    evals = {l: np.linalg.eigh(jy[l]) for l in jy}
    starts = {}
    for (l, n, m), i in index.items():
        if m == -l:
            starts[(l, n)] = i

    def rot(psi):
        R = np.zeros((N, N))
        for (l, n), i in starts.items():
            w, V = evals[l]
            d = (V * np.exp(-1j * psi * w)) @ V.conj().T
            R[i:i + 2 * l + 1, i:i + 2 * l + 1] = d.real
        return R

    return np.asarray(lam), B, rot


def _free_axial_signal(eff, dt, diffusivity):
    """The free-diffusion factor for an axially balanced, effective waveform."""
    F = np.concatenate([[0.0], np.cumsum(eff) * dt])
    if abs(F[-1]) > ECHO_RTOL * float(np.abs(eff).sum()) * dt:
        raise ValueError(f"the waveform leaves the axial moment {F[-1]:.3e} T s/m at its end; "
                         "give an axially refocused waveform for an infinite pore")
    F = F[:-1]
    exponent = dt * float(np.sum(F * F + F * eff * dt + eff * eff * dt * dt / 3.0))
    return complex(np.exp(-GAMMA ** 2 * float(diffusivity) * exponent))


def _sphere_axes(pore, n_modes):
    """The completed sphere basis and its three Cartesian position matrices."""
    lam, Z, rotate_y = _sphere_basis(pore, n_modes)
    R = rotate_y(np.pi / 2)
    X = R @ Z @ R.T
    l_max, n_radial = n_modes
    m = np.concatenate([np.tile(np.arange(-l, l + 1), n_radial) for l in range(l_max + 1)])
    phase = np.exp(-0.5j * np.pi * m)
    Y = phase[:, None] * X * phase.conj()[None, :]
    return lam, np.stack([X, Y, Z])


def dephasing_ratio(g_max, D, size_m):
    """``x = R / l_G``: the pore radius ``R = size_m / 2`` over the dephasing length ``l_G = (D / (gamma g_max))^(1/3)``
    (m), the distance over which diffusion during the time ``l_G^2 / D`` winds the phase by one radian at the
    largest gradient ``g_max`` (T/m). Infinite for ``D = 0`` with a gradient, zero without one."""
    if g_max == 0:
        return 0.0
    if D == 0:
        return float("inf")
    return 0.5 * float(size_m) * (GAMMA * float(g_max) / float(D)) ** (1.0 / 3.0)


def _state_count(shape, modes, turning=True):
    """The dimension of the mode space of ``modes = (angular, radial)``: the completed basis of a turning waveform, or
    the plain one of a projected waveform."""
    m_max, n_max = modes
    if not turning:
        return (m_max + 1) * n_max
    return (m_max + 1) ** 2 * n_max if shape == "sphere" else (2 * m_max + 1) * n_max


def required_modes(shape, g_max, D, size_m):
    """The historical ``(angular, radial)`` estimate fitted to the two-lobe examples below. The count follows the pore radius ``R`` over the dephasing length ``l_G = (D / (gamma g_max))^(1/3)``
    of the largest gradient ``g_max`` (T/m), ``x = R / l_G`` (:func:`dephasing_ratio`; the phase wound across the pore
    in the time ``l_G^2 / D`` is ``x`` radians, and the modes must resolve it)::

        angular = ceil(1.4 x + 0.6),    radial = ceil(1.3 x)

    (at least ``(4, 3)``, the smallest count the fit covers)

    ``size_m`` is the diameter. The rule was fitted on a sphere and a cylinder (``D = 3 um^2/ms``, two lobes of 4 ms in 15 ms, radius 2 to 40 um, ``g_max`` 0.05 to
    0.6 T/m, ``x`` 0.3 to 15) against the one-axis signal at (32, 24) modes; the absolute error of the signal at the
    count it gives is stated in the changelog."""
    x = dephasing_ratio(g_max, D, size_m)
    if not np.isfinite(x):
        raise ValueError("n_modes: a free diffusivity D = 0 with a gradient has no converged truncation; give D > 0")
    return max(4, int(np.ceil(_ANGULAR_SLOPE * x + _ANGULAR_OFFSET))), max(3, int(np.ceil(_RADIAL_SLOPE * x)))


def _runtime_work(g, turning):
    """Count exponentials, dense matrix products, and matrix-vector products."""
    runs = _runs(g)
    if not turning:
        if len(runs) > _MAX_EXACT_RUNS:
            return 0, 0, 2 * np.count_nonzero(g)
        nonzero = [(round(amp, 18), ns) for amp, ns in runs if amp]
        return len(set(nonzero)), len(nonzero), 0

    intervals: dict[tuple[float, ...], int] = {}
    nonzero = [(amp, ns) for amp, ns in runs if any(amp)]
    for amp, ns in nonzero:
        intervals[amp] = gcd(intervals[amp], ns) if amp in intervals else ns
    powers = [ns // intervals[amp] for amp, ns in nonzero]
    # Binary powering uses squarings and products of the selected powers.
    products = sum(power.bit_length() + power.bit_count() - 2 for power in powers)
    return len(intervals), products, len(nonzero)


def _quick_modes(shape, modes, state_limit, turning):
    """Maximise the affordable state count within the selected orders, breaking ties by balance."""
    if shape == "plane":
        return state_limit - 1
    angular, radial = modes
    best = (0, 1)
    best_key = (0, 0)
    for l in range(angular + 1):
        per_radial = _state_count(shape, (l, 1), turning)
        n = min(radial, state_limit // per_radial)
        if n == 0:
            break
        key = (per_radial * n, min((l + 1) * radial, n * (angular + 1)))
        if key > best_key:
            best, best_key = (l, n), key
    return best


@lru_cache(maxsize=None)
def _seconds_per_cube():
    """Seconds per cubed state of one dense complex matrix exponential on this machine, now: the best of two timings
    of a ``_PROBE_STATES``-state exponential after one warm-up (about 0.1 s in all, taken once per process). The
    generator of the probe has a norm of the order of 10, as a pore's does (a few squarings); the exponentials of a
    pore then cost this per ``n ** 3`` to within a factor of about 1.5. The estimate counts the exponentials and
    products only: the first call at an ``n_modes`` also builds the mode matrices, which the process keeps
    (for a cylinder at (20, 18), 12 s on one thread)."""
    expm = need("scipy.linalg").expm
    n = _PROBE_STATES
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n))
    H = 4.0 * (0.3 * np.diag(np.arange(n) / n) + 0.5j * (A + A.T) / np.sqrt(n))
    expm(-H)
    best = float("inf")
    for _ in range(2):
        start = perf_counter()
        expm(-H)
        best = min(best, perf_counter() - start)
    return best / n ** 3


def _warn_runtime(shape, modes, g, turning, required, stacklevel):
    exponentials, products, steps = _runtime_work(g, turning)
    if not (exponentials or products or steps):
        return
    states = modes + 1 if shape == "plane" else _state_count(shape, modes, turning)

    def cubes(n):
        # A dense product costs roughly one twentieth of the small Padé exponential.
        return (exponentials + products / 20) * n ** 3 + steps / 20 * n ** 2

    if _SLOWEST_SECONDS_PER_CUBE * cubes(states) <= _WARN_SECONDS:
        return                  # quick on any machine: no need to time this one
    per_cube = _seconds_per_cube()

    def seconds(n):
        return per_cube * cubes(n)

    estimate = seconds(states)
    if estimate <= _WARN_SECONDS:
        return
    lo, hi = 0, states
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if seconds(mid) <= _WARN_SECONDS:
            lo = mid
        else:
            hi = mid
    message = f"The {shape} signal with {states} states may take about {estimate:.3g} s."
    if lo > 0:
        quick = _quick_modes(shape, modes, lo, turning)
        message += f" For a quick look, give n_modes={quick}."
        if required is not None and (quick[0] < required[0] or quick[1] < required[1]):
            message += f" This is below the truncation rule's count {required}."
    warnings.warn(message, UserWarning, stacklevel=stacklevel)


class ModeConvergence(NamedTuple):
    """Selected basis, basis giving the largest observed change, and that absolute change in magnitude."""

    n_modes: tuple[int, int]
    comparison_modes: tuple[int, int]
    truncation_error: float


class _SplitConvergence(NamedTuple):
    n_modes: tuple[int, int] | None
    comparison_modes: tuple[int, int] | None
    truncation_error: float | None
    split_error: float


def _mode_pair(n_modes):
    modes = _real_array("n_modes", n_modes)
    if (modes.shape != (2,) or not np.all(np.isfinite(modes)) or np.any(modes != np.floor(modes))
            or modes[0] < 0 or modes[1] < 1):
        raise ValueError("n_modes must be an integer pair (non-negative angular order, positive radial count)")
    return int(modes[0]), int(modes[1])


def _mode_seed(g, dt, D, radius):
    q = GAMMA * dt * np.cumsum(g, axis=0)
    peak = float(np.linalg.norm(q, axis=1).max(initial=0.0))
    if not np.isfinite(peak):
        raise ValueError("q must be finite")
    if peak == 0:
        return (0, 1), peak
    # The equivalent time at peak q gives a diffusion length for the encoded phase.
    # Diffusion damps wavenumbers above its inverse, but the instantaneous gradient
    # can replenish them over the dephasing length. Cap this seed at the pulse bandwidth.
    q = np.vstack([np.zeros(g.shape[1]), q / peak])
    hold = dt / 3 * np.sum(q[:-1] ** 2 + q[:-1] * q[1:] + q[1:] ** 2)
    diffusion = np.sqrt(D * hold)
    gradient = float(np.max(np.linalg.norm(g, axis=1)))
    band = radius * peak
    if diffusion > 0:
        band = min(band, max(radius / diffusion, radius * np.cbrt(GAMMA * gradient / D)))
    return (max(2, ceil(0.8 * band)), max(2, 1 + ceil(band / np.pi))), peak


def _checked_modes(shape, g, dt, D, size, n_modes, target_error, solve, *, turning=False):
    target = _real_array("target_error", target_error)
    if target.ndim != 0 or not 0 < target <= 1:
        raise ValueError("target_error must be a positive absolute error at most 1")
    seed, peak = _mode_seed(g, dt, D, size / 2)
    modes = seed if n_modes is None else _mode_pair(n_modes)

    def evaluate(pair):
        if not peak:
            return 1.0
        if not _affordable(shape, pair, g, dt, D, size, turning):
            raise ValueError(f"n_modes: {shape} of diameter {size:.6g} m at peak q={peak:.6g} rad/m "
                             f"needs pair {pair} for the solve or truncation check, exceeding the resource limit")
        return solve(pair)

    cache = {}

    def at(pair):
        if pair not in cache:
            cache[pair] = evaluate(pair)
        return cache[pair]

    value = at(modes)
    while True:
        l, n = modes
        if not peak:
            return value, ModeConvergence(modes, modes, 0.0)
        # Grow both axes by at least two to avoid an apparent plateau at one added order.
        # An explicit pair below the seed is compared at least as far out as the seed.
        minimum = max(seed[0], l) + 2, max(seed[1], n) + 2
        larger = max(minimum[0], l + l // 4), max(minimum[1], n + n // 4)
        if larger != minimum and not _affordable(shape, larger, g, dt, D, size, turning):
            larger = minimum
        reference = at(larger)
        comparison = larger
        error = float(abs(abs(value) - abs(reference)))
        # Check an adjacent basis too before accepting. A jump across several
        # orders can hide an intermediate change when truncation is non-monotonic.
        threshold = target if n_modes is not None else target / 2
        if error <= threshold:
            adjacent = l + 1, n + 1
            near_error = float(abs(abs(value) - abs(at(adjacent))))
            if near_error > error or not np.isfinite(near_error):
                error, comparison = near_error, adjacent
        if not np.isfinite(error):
            raise ValueError(f"n_modes={modes} and {comparison} produced a nonfinite truncation measurement")
        if error <= threshold or n_modes is not None:
            if error > target:
                warnings.warn(f"n_modes={modes} changes the {shape} signal by {error:.6g} at {comparison}, "
                              f"exceeding target_error={float(target):.6g}", UserWarning,
                              stacklevel=3 if turning else 4)
            return value, ModeConvergence(modes, comparison, error)
        # Check which cutoff changed the signal. Keeping an already resolved
        # cutoff avoids multiplying the size of the completed basis needlessly.
        for pair in ((l, larger[1]), (larger[0], n), larger):
            value = at(pair)
            if abs(abs(value) - abs(reference)) <= threshold:
                modes = pair
                break


def _sparse_work(shape, modes, g, dt, D, size):
    l, n = modes
    states = _state_count(shape, modes)
    runs = [(np.linalg.norm(amp), ns) for amp, ns in _runs(g) if any(amp)]
    # A bound on the generator bandwidth and a conservative count of sparse
    # matrix-vector products for the exponential action, including scaling.
    decay = D * ((l + np.pi * (n + 1)) / (size / 2)) ** 2
    work = sum(25 + 4 * dt * ns * (decay + GAMMA * amp * size / 2) for amp, ns in runs)
    return states * (1 + (6 if shape == "sphere" else 2) * n) * work


def _dense_vector(shape, modes, g, dt, D, size):
    # Dense exponentials reuse propagators and cope well with stiff, small pores.
    states = _state_count(shape, modes)
    exponentials, products, _ = _runtime_work(g, True)
    l, n = modes
    stiff = D * dt * ((l + np.pi * n) / (size / 2)) ** 2 > 2
    return (states <= 320 and (exponentials <= _MAX_EXACT_RUNS or stiff)
            and (exponentials + products / 20) * states ** 3 <= _MAX_MODE_WORK)


def _affordable(shape, modes, g, dt, D, size, turning):
    states = _state_count(shape, modes, turning)
    if turning and not _dense_vector(shape, modes, g, dt, D, size):
        return (states <= _MAX_SPARSE_STATES and states * modes[1] <= _MAX_SPARSE_RADIAL_STATES
                and _state_count(shape, modes, False) <= _MAX_DEFAULT_STATES
                and _sparse_work(shape, modes, g, dt, D, size) <= _MAX_SPARSE_WORK)
    exps, products, steps = _runtime_work(g if turning else g[:, 0], turning)
    return states <= _MAX_DEFAULT_STATES and (exps + products / 20) * states ** 3 + steps * states ** 2 <= _MAX_MODE_WORK


@lru_cache(maxsize=8)
def _sparse_axes(shape, modes):
    """Unit Cartesian operators, using adjacent angular orders and radial overlap blocks."""
    sparse = need("scipy.sparse")
    angular, radial = modes
    sphere = shape == "sphere"
    lam, B = _wall_scaled_modes(angular, radial, 3 if sphere else 2)
    l, n = np.indices((angular + 1, radial))
    axes: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
    if sphere:
        widths = 2 * l + 1
        starts = l ** 2 * radial + n * widths
        N = (angular + 1) ** 2 * radial
        axes = [[], [], []]
        for k in range(angular):
            m = np.arange(-k, k + 1)
            i = starts[k, :, None, None] + m + k
            j = starts[k + 1, None, :, None] + m + k + 1
            block = B[k * radial:(k + 1) * radial, (k + 1) * radial:(k + 2) * radial, None] / (k + 1)
            axes[2].append((i, j, block * np.sqrt((k + 1) ** 2 - m ** 2)))
            for shift in (-1, 1):
                x = -shift * block * np.sqrt((k + 1 + shift * m) * (k + 2 + shift * m)) / 2
                axes[0].append((i, j + shift, x))
                axes[1].append((i, j + shift, 1j * shift * x))
    else:
        # Use the equivalent complex Fourier basis, with radial orders inside each m.
        m = np.arange(-angular, angular + 1)
        widths = np.ones((len(m), radial), dtype=int)
        lam = lam.reshape(-1, radial)[abs(m)].ravel()
        N = len(lam)
        B = B.reshape(angular + 1, radial, angular + 1, radial)
        axes = [[], []]
        for k in range(len(m) - 1):
            i, j = k * radial + n[0, :, None], (k + 1) * radial + n[0, None, :]
            x = B[abs(m[k]), :, abs(m[k + 1]), :] / (np.sqrt(2) if 0 in m[k:k + 2] else 1)
            axes[0].append((i, j, x))
            axes[1].append((i, j, 1j * x))

    operators = []
    for blocks in axes:
        A = sparse.csr_matrix((N, N), dtype=complex)
        if blocks:
            i, j, v = [np.concatenate([a.ravel() for a in arrays])
                       for arrays in zip(*(np.broadcast_arrays(*block) for block in blocks))]
            A = sparse.csr_matrix((v, (i, j)), shape=(N, N))
        operators.append(A + A.conj().T)
    return np.repeat(lam, widths.ravel()), operators


@lru_cache(maxsize=8)
def _dense_axes(shape, modes, size):
    pore = MatrixPore(shape, size, 1.0, n_modes=modes)
    if shape == "sphere":
        return _sphere_axes(pore, modes)
    lam, X, rotate_z = _cylinder_basis(pore, modes)
    R = rotate_z(np.pi / 2)
    return lam, np.stack([X, R @ X @ R.T])


def _vector_echo(shape, modes, g, dt, D, size):
    if _dense_vector(shape, modes, g, dt, D, size):
        lam, axes = _dense_axes(shape, modes, size)
        return _echo(lam, D, axes, g, dt, reuse_steps=True)
    lam, axes = _sparse_axes(shape, modes)
    decay = -D * lam / (size / 2) ** 2
    diagonal = need("scipy.sparse").diags(decay, format="csr")
    action = need("scipy.sparse.linalg").expm_multiply
    state = np.zeros(len(lam), dtype=complex)
    ground = 0 if shape == "sphere" else modes[0] * modes[1]
    state[ground] = 1
    for amp, ns in _runs(g):
        tau = dt * ns
        if any(amp):
            generator = diagonal - (1j * GAMMA * size / 2) * sum(a * B for a, B in zip(amp, axes))
            state = action(tau * generator, state, traceA=tau * decay.sum())
        else:
            state *= np.exp(tau * decay)
    return state[ground]


def _physical_scalar(name, value, *, zero=False):
    v = _real_array(name, value)
    if v.ndim != 0 or not np.isfinite(v) or v < 0 or (v == 0 and not zero):
        raise ValueError(f"{name} must be a finite {'non-negative' if zero else 'positive'} scalar")
    return float(v)


def _projected(shape, g, dt, D, size, n_modes, target_error, *, refocus=(), effective=None):
    def solve(pair):
        return MatrixPore(shape, size, D, n_modes=pair).signal(g, dt, refocus=refocus)

    schedule = g if effective is None else effective
    return _checked_modes(shape, schedule[:, None], dt, D, size, n_modes, target_error, solve)


# ------------------------------------------------------------------ steady-state diffusion-weighted SSFP in a pore
class PoreSteadyState(NamedTuple):
    """The result of :meth:`MatrixPore.steady_state`: ``signal`` (complex, the voxel's mean at the end of a
    repetition), ``mode_info`` (:class:`ModeConvergence` of the basis, ``None`` for the plane), ``n_winding`` (the
    number of ``theta`` solved, 1 for a waveform without net area), ``winding_truncation`` (the largest harmonic
    of the circle over ``theta`` relative to the largest signal, 0 for one solve), ``target_error`` and ``mz``
    (the pore's mean longitudinal magnetisation at the same moment)."""

    signal: complex
    mode_info: ModeConvergence | None
    n_winding: int
    winding_truncation: float
    target_error: float
    mz: float


class _SSFP(NamedTuple):
    g: np.ndarray
    dt: float
    TR: float
    flip_deg: float
    phase_deg: float
    T1: float
    T2: float
    theta: np.ndarray


def _ssfp_problem(pore, waveform, dt, TR, flip_deg, T1, T2, phase_deg, n_winding):
    if pore.shape not in DEFAULT_MODES:
        raise ValueError(f"the steady state is solved for a plane, a cylinder and a sphere, not a {pore.shape}")
    dt = _physical_scalar("dt", dt)
    TR = _physical_scalar("TR", TR)
    T1, T2 = _physical_scalar("T1", T1), _physical_scalar("T2", T2)
    flip, phase = float(_real_array("flip_deg", flip_deg)), float(_real_array("phase_deg", phase_deg))
    if isinstance(waveform, tuple):
        if len(waveform) != 2:
            raise ValueError("a waveform given as a tuple is (G, tau): an amplitude (T/m) and a duration (s)")
        G, tau = float(_real_array("G", waveform[0])), _physical_scalar("tau", waveform[1])
        steps = tau / dt
        if abs(steps - round(steps)) > 1e-6 * max(1.0, steps):
            raise ValueError(f"tau={tau:.6g} s is not a whole number of steps of dt={dt:.6g} s")
        g = np.full(int(round(steps)), G)
    else:
        g = _real_array("waveform", waveform)
        if g.ndim != 1 or len(g) == 0 or not np.all(np.isfinite(g)):
            raise ValueError("waveform must be a finite non-empty 1-D array of amplitudes (T/m), or a tuple (G, tau)")
    if len(g) * dt > TR * (1.0 + 1e-9):
        raise ValueError(f"the waveform lasts {len(g) * dt:.6g} s, longer than TR={TR:.6g} s")
    area = float(np.sum(g) * dt)
    if abs(area) <= ECHO_RTOL * float(np.sum(np.abs(g)) * dt):
        theta = np.zeros(1)                                    # no net area: no winding over the voxel
    else:
        count = int(n_winding)
        if count < 2 or count != n_winding:
            raise ValueError(f"n_winding is an integer of at least 2 for a waveform with net area, not {n_winding!r}")
        theta = 2.0 * np.pi * np.arange(count) / count
    return _SSFP(g, dt, TR, flip, phase, T1, T2, theta)


def _ssfp_seed(pore, problem):
    """The pore's own first choice of modes for this waveform (an int for the plane)."""
    if pore.shape == "plane":
        return DEFAULT_MODES["plane"]
    return _mode_seed(problem.g[:, None], problem.dt, pore.D, pore.size / 2)[0]


def _ssfp_blocks(pore, problem):
    """The interval's three propagators over the pore's modes: ``P`` (N, N) of ``M+`` (waveform, rest, ``exp(-TR/T2)``,
    the partner's is its conjugate) and the diagonal ``ez`` of ``Mz``."""
    p, lam = problem, pore.lam
    rest = p.TR - len(p.g) * p.dt
    P = _propagator(lam, pore.D, pore.B[None], p.g[:, None], p.dt)
    P = np.exp(-max(rest, 0.0) * pore.D * lam)[:, None] * P * np.exp(-p.TR / p.T2)
    return P, np.exp(-p.TR * (pore.D * lam + 1.0 / p.T1))


def _ssfp_map(pore, problem):
    """The affine map of one repetition at every ``theta``: ``A`` (n_theta, 3N, 3N) and ``b`` (3N,) acting on the
    stacked ``(M+, partner, Mz)`` mode coefficients."""
    P, ez = _ssfp_blocks(pore, problem)
    N, p = len(pore.lam), problem
    pulse = np.kron(rf_operator(p.flip_deg, p.phase_deg), np.eye(N))
    A = np.zeros((len(p.theta), 3 * N, 3 * N), complex)
    for j, th in enumerate(p.theta):
        A[j, :N, :N] = np.exp(1j * th) * P
        A[j, N:2 * N, N:2 * N] = np.exp(-1j * th) * P.conj()
        A[j, 2 * N:, 2 * N:] = np.diag(ez)
    b = np.zeros(3 * N, complex)
    b[2 * N] = 1.0 - ez[0]                                      # Mz grows back in the uniform mode alone
    return A @ pulse, b


def _winding_harmonic(values):
    """The largest harmonic of the circle over ``theta`` that ``len(values)`` points can resolve, over the largest
    value: what the finite number of ``theta`` could be aliasing into the mean."""
    if len(values) < 2:
        return 0.0
    spectrum = np.abs(np.fft.fft(values)) / len(values)
    top = max(len(values) // 2 - 1, 1)
    scale = np.abs(values).max()
    return float(spectrum[[top, -top, len(values) // 2]].max() / scale) if scale > 0 else 0.0


def _ssfp_solve(pore, problem):
    """``(signal, theta, winding_truncation, mz)`` of the steady state ``(1 - A)^-1 b`` mean over ``theta``."""
    A, b = _ssfp_map(pore, problem)
    n = A.shape[1]
    x = np.linalg.solve(np.eye(n)[None] - A, np.broadcast_to(b[None, :, None], (len(A), n, 1)))[:, :, 0]
    echo = x[:, 0]
    mz = x[:, 2 * len(pore.lam)].real
    return complex(echo.mean()), problem.theta, _winding_harmonic(echo), float(mz.mean())


def _ssfp_echoes(pore, problem, count):
    A, b = _ssfp_map(pore, problem)
    x = np.zeros((len(A), A.shape[1]), complex)
    x[:, 2 * len(pore.lam)] = 1.0
    out = np.empty(count, complex)
    for k in range(count):
        x = np.einsum("tij,tj->ti", A, x) + b[None]
        out[k] = x[:, 0].mean()
    return out


def _check_winding(winding, tol):
    if winding > tol:
        raise ValueError(f"the mean over the voxel is truncated: the highest harmonic of theta holds {winding:.3g} "
                         f"of the largest signal, above winding_tol={tol:g}; raise n_winding")


def _checked_ssfp(pore, problem, target_error, signal_at):
    """Select and check the pore's modes for the steady state with the rule of :func:`matrix_restricted_signal`
    (:func:`_checked_modes`: the absolute change in the magnitude at a larger basis). Returns ``(info, pore)``,
    the measurement (``None`` for the plane and for a waveform without gradient) and the pore at the settled basis."""
    D, size, shape = pore.D, pore.size, pore.shape
    if shape == "plane":
        n = pore._key
        larger = n + max(2, n // 4)
        error = float(abs(abs(signal_at(pore)) - abs(signal_at(MatrixPore(shape, size, D, n_modes=larger)))))
        if not np.isfinite(error) or error > target_error:
            raise ValueError(f"n_modes={n} changes the plane's steady state by {error:.6g} at {larger}, above "
                             f"target_error={float(target_error):g}; give more cosine modes")
        return None, pore
    if not np.any(problem.g):
        return None, MatrixPore(shape, size, D, n_modes=(0, 1))
    modes = None if pore._adaptive else pore._key
    _, info = _checked_modes(shape, problem.g[:, None], problem.dt, D, size, modes, target_error,
                             lambda pair: signal_at(MatrixPore(shape, size, D, n_modes=pair)))
    return info, MatrixPore(shape, size, D, n_modes=info.n_modes)


def matrix_restricted_signal(shape, g_axis, dt, D, size_m, *, n_modes=None, target_error=1e-4, return_info=False):
    """Restricted signal magnitude for a piecewise-constant gradient (T/m), step ``dt`` (s) and diffusivity ``D`` (m²/s).

    Use a projected 1-D waveform or, for a sphere or cylinder of diameter ``size_m`` (m), a waveform of shape
    ``(n_steps, 3)``. Give cylinder gradients in the pore frame (balanced along the free z axis). Fold refocusing
    signs into the waveform.

    For cylinders and spheres, the default pair is refined until the change in magnitude at a larger basis is
    within ``target_error`` (absolute), with headroom for the finite comparison basis. A supplied pair is used as given
    and warns if the measured change exceeds the target. Planes use a fixed cosine truncation.

    Scalar waveforms with more than 64 constant runs take their steps from a table in the amplitude and are exact at those
    steps like the others (:meth:`MatrixPore.signal`). As a check of it they are computed once more at half the step, the
    amplitudes repeated: the result is returned once its absolute change in magnitude at the same basis is within
    ``target_error``. An unaffordable solve or comparison raises
    ValueError. Set ``return_info=True`` for ``(signal, info)``. For such waveforms, ``info.split_error`` is that measured
    change (rounding, unless the basis is too large for the table), alongside the usual basis fields (all ``None`` for planes) measured at the returned time step. Exact
    propagation returns ``ModeConvergence`` for round pores and ``None`` for planes. Resample a continuous waveform
    separately to assess the effect of its original sampling.
    """
    g = _real_array("g_axis", g_axis)
    vector = g.ndim == 2
    if not isinstance(shape, str) or shape not in (VECTOR_DEFAULT_MODES if vector else DEFAULT_MODES):
        raise ValueError(f"shape {shape!r} is unsupported for this waveform")
    if (g.ndim != 1 and (not vector or g.shape[1] != 3)) or len(g) == 0 or not np.all(np.isfinite(g)):
        raise ValueError("g_axis must be a finite non-empty projected or three-axis waveform")
    dt = _physical_scalar("dt", dt)
    D = _physical_scalar("D", D, zero=True)
    size = _physical_scalar("size_m", size_m)
    if not vector and np.count_nonzero(g[1:] != g[:-1]) >= _MAX_EXACT_RUNS:
        target = _physical_scalar("target_error", target_error)
        if target > 1:
            raise ValueError("target_error must be a positive absolute error at most 1")
        fixed: int | tuple[int, int] | None = None
        if shape == "plane":
            modes = DEFAULT_MODES[shape] if n_modes is None else n_modes
            if not isinstance(modes, (int, np.integer)):
                raise ValueError(f"a plane has one mode index: n_modes is the count of cosine modes (an int), not {modes!r}")
            fixed = int(modes)
            _warn_runtime(shape, fixed, g, False, None, stacklevel=3)
        elif n_modes is not None:
            fixed = _mode_pair(n_modes)
        # Compare bases at one time resolution, and time resolutions at one basis.
        # Cache the previous level in case it already evaluated the selected basis.
        previous: dict[int | tuple[int, int], float] = {}
        while True:
            finer = np.repeat(g, 2)
            half_dt = dt / 2
            current: dict[int | tuple[int, int], float] = {}

            def solve(pair, *, amplitudes=finer, step=half_dt, cache=current):
                if pair not in cache:
                    pore = MatrixPore(shape, size, D, n_modes=pair)
                    cache[pair] = float(abs(pore.signal(amplitudes, step)))
                return cache[pair]

            mode_info: ModeConvergence | None = None
            pair: int | tuple[int, int]
            if isinstance(fixed, int):
                # The round-pore mode check enforces this work limit for its bases.
                states = fixed + 1
                if 2 * np.count_nonzero(finer) * states ** 2 > _MAX_MODE_WORK:
                    raise ValueError("time split: refinement exceeds the resource limit")
                pair = fixed
            elif fixed is None:
                _, mode_info = _checked_modes(shape, finer[:, None], half_dt, D, size, None, target, solve)
                pair = mode_info.n_modes
            else:
                pair = fixed
                if not _affordable(shape, pair, finer[:, None], half_dt, D, size, False):
                    raise ValueError("time split: refinement exceeds the resource limit for n_modes")

            coarse = solve(pair, amplitudes=g, step=dt, cache=previous)
            signal = solve(pair)
            split_error = abs(signal - coarse)
            if not np.isfinite(split_error):
                raise ValueError("time split produced a nonfinite convergence measurement")
            if split_error <= target:
                if isinstance(fixed, tuple):
                    _, mode_info = _checked_modes(shape, finer[:, None], half_dt, D, size, pair, target, solve)
                chosen, comparison, truncation = (None, None, None) if mode_info is None else mode_info
                return (signal, _SplitConvergence(chosen, comparison, truncation, split_error)) if return_info else signal
            g, dt, previous = finer, half_dt, current
    elif vector:
        transverse = g[:, :2] if shape == "cylinder" else g
        axial = _free_axial_signal(g[:, 2], dt, D) if shape == "cylinder" else 1.0
        value, info = _checked_modes(shape, transverse, dt, D, size, n_modes, target_error,
                                     lambda pair: _vector_echo(shape, pair, transverse, dt, D, size) * axial,
                                     turning=True)
        if not np.any(transverse):
            value = axial
    elif shape == "plane":
        modes = DEFAULT_MODES[shape] if n_modes is None else n_modes
        if isinstance(modes, (int, np.integer)):
            _warn_runtime(shape, int(modes), g, False, None, stacklevel=3)
        value, info = MatrixPore(shape, size, D, n_modes=modes).signal(g, dt), None
    else:
        value, info = _projected(shape, g, dt, D, size, n_modes, target_error)
    signal = float(abs(value))
    return (signal, info) if return_info else signal


def matrix_restricted_batch(shape, g_axes, dt, D, size_m, *, n_modes=None, target_error=1e-4, return_info=False):
    """Evaluate the schedules separately, reusing cached mode matrices. With ``return_info``, also return their
    mode information in measurement order."""
    rows = [matrix_restricted_signal(shape, g, dt, D, size_m, n_modes=n_modes, target_error=target_error,
                                     return_info=True) for g in g_axes]
    signals = np.array([value for value, _ in rows])
    return (signals, tuple(info for _, info in rows)) if return_info else signals
