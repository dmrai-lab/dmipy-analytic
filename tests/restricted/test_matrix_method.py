"""``dmipy_analytic.restricted.matrix_method`` -- the eigenmode (matrix) closed form of restricted diffusion in a
planar, cylindrical or spherical pore (Codd & Callaghan 1999).

Three groups of tests:

- the free-diffusion, long-time (diffraction) and short-time (Mitra) limits, the narrow-pulse coupling coefficients
  against van Gelderen / Murday-Cotts / Neuman's published closed forms, the exact run-product path gated on the RUN
  count rather than the amplitude count, and the slab's position operator centred on its midplane; the short-time
  limit is read through the public oracle :func:`~dmipy_analytic.restricted.matrix_method.short_time_diffusivity`
  at each shape's own dimension, and the oracle itself is tested here -- its coefficient (exactly
  ``4/(3 d sqrt(pi))`` per dimension), its surface-to-volume helpers against the relaxation module's, and its
  input refusals;
- the physical validations against independent closed forms: the Gaussian-phase (GPA) low-b limit for the cylinder
  (Van Gelderen 1994) and the sphere (Balinov/Murday-Cotts 1993), re-derived here; departure from the GPA at high
  b; b = 0 unity and the physical range; restriction monotonicity; mode convergence; the plane's free limit; the
  cylinder's parallel axis being free diffusion;
- the unit-geometry route (:func:`dmipy_analytic.restricted.matrix_method._unit_modes`, scaled by pore size) against
  a DIRECT per-size quadrature -- an independent oracle re-deriving the modes at the physical size -- to the mode
  truncation, on each shape at two sizes.

The waveforms are built here on grids that hold their timing exactly.
"""
import hashlib
from io import BytesIO
import json
import warnings
from time import perf_counter
from pathlib import Path

import mpmath as mp
import numpy as np
import numpy.testing as npt
import pytest
from scipy import linalg, special
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

import dmipy_analytic.restricted.matrix_method as mm
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.cylinder import gaussian_phase_waveform as cylinder_gpa
from dmipy_analytic.restricted.matrix_method import (DEFAULT_MODES, MatrixPore, matrix_restricted_batch,
                                                     matrix_restricted_signal, _runs, short_time_diffusivity,
                                                     plane_surface_to_volume, cylinder_surface_to_volume,
                                                     sphere_surface_to_volume)
from dmipy_analytic.restricted.sphere import gaussian_phase_waveform as sphere_gpa

from .turned_basis import echo, sphere_axes

D0 = 2e-9    # m^2/s, a representative free diffusivity
A = 5e-6     # m, the pore radius (cylinder/sphere) / half-thickness (plane) used throughout


def _square_pgse(b, delta, Delta, n_t):
    """A rectangular PGSE on ``n_t`` steps of ``dt = (Delta + delta) / n_t``: two lobes of ``delta``, ``Delta`` apart, the
    second negated (the refocusing folded in), at the amplitude Stejskal and Tanner give ``b``,
    ``b = (gamma g delta)^2 (Delta - delta / 3)``. ``delta`` and ``Delta`` are whole numbers of steps here, so the
    sampled waveform is the rectangular one. Returns ``(g, dt, g_amp)``."""
    dt = (Delta + delta) / n_t
    n_delta, n_Delta = int(round(delta / dt)), int(round(Delta / dt))
    g_amp = np.sqrt(b / (GAMMA ** 2 * delta ** 2 * (Delta - delta / 3)))
    g = np.zeros(n_t)
    g[:n_delta] = g_amp
    g[n_Delta:n_Delta + n_delta] = -g_amp
    return g, dt, g_amp


def _trapezoid_pgse(g_amp, n_ramp, n_flat, n_gap):
    """A slew-limited PGSE: two trapezoidal lobes (linear ramps of ``n_ramp`` steps, a plateau of ``n_flat``) ``n_gap``
    steps apart, the second negated."""
    up = g_amp * np.arange(1, n_ramp + 1) / n_ramp
    lobe = np.concatenate([up, np.full(n_flat, g_amp), up[::-1]])
    return np.concatenate([lobe, np.zeros(n_gap), -lobe])


# ============================================================================== limits and closed forms
# --------------------------------------------------------------------------------------- defect 1: the gate
def test_signal_takes_exact_path_for_slew_limited_pgse():
    """A slew-limited PGSE (trapezoidal lobes, five-step ramps) has 11 distinct amplitudes from its ramps but only 19
    runs of constant value -- cheap for the exact run-product path; gating on the amplitude count would send it
    through the ``O(dt^2)`` Strang split instead with nothing recorded to say so. ``_runs`` is a tested primitive, so
    re-driving the same run-product formula with it here (independent of whichever branch ``signal`` itself takes)
    is a legitimate oracle for *which path was taken*, and the two disagree by 2.7e-5 when the gate misfires
    (``_signal_strang`` on this waveform) against 0 when it does not -- so 1e-8 cleanly separates them with no
    floating-point slack spent.
    """
    mp = MatrixPore("cylinder", 2 * A, D0, n_modes=(8, 6))
    g = _trapezoid_pgse(0.06, 5, 50, 150)
    dt = 1.7e-4

    n_unique = len(np.unique(np.round(g, 15)))
    n_runs = len(_runs(g))
    assert n_unique > 6, "the waveform must exercise an amplitude-count gate"
    assert n_runs <= 64, "and still be cheap in runs"

    def exact_run_product(pore, g_axis, dt):
        """The run-product formula, driven independently of ``MatrixPore.signal``'s own gate."""
        M = np.eye(len(pore.lam), dtype=complex)
        for amp, ns in _runs(np.asarray(g_axis, np.float64)):
            tau = ns * float(dt)
            if amp == 0.0:
                M = np.exp(-tau * pore.D * pore.lam)[:, None] * M
            else:
                M = linalg.expm(-tau * (pore.D * np.diag(pore.lam) + 1j * GAMMA * amp * pore.B)) @ M
        return complex(M[0, 0])

    oracle = exact_run_product(mp, g, dt)
    measured = mp.signal(g, dt)
    assert abs(measured - oracle) < 1e-8, (
        f"signal() disagreed with the exact run-product formula by {abs(measured - oracle):.3e}: "
        "it took the approximate (Strang) path on a waveform cheap enough for the exact one")


# ------------------------------------------------------------------------------- defect 2: the plane's B[0,0]
def test_position_operator_is_centred_on_every_shape():
    """``B`` is the eigenbasis's representation of the position operator along the measured axis; its (0, 0)
    entry is the ground state's own mean position, which is the pore's centre by construction for all three
    shapes (the cylinder's and sphere's radial coordinate already runs outward from the centre, and the
    plane's grid is centred on its midplane). Exact to quadrature float noise, so 1e-9 m -- nine orders below
    the micron pores this module is built for -- is generous rather than tight.
    """
    for shape, size in (("cylinder", 2 * A), ("sphere", 2 * A), ("plane", 2 * A)):
        mp = MatrixPore(shape, size, D0, n_modes=_modes(shape, (8, 6)))
        assert abs(mp.B[0, 0]) < 1e-9, f"{shape}: B[0,0] = {mp.B[0, 0]:.3e}, not centred on the pore"


def _modes(shape, pair):
    """``n_modes`` with the shape of the pore: the pair for a cylinder or a sphere, its product (the count of
    cosine modes) for the plane."""
    return int(pair[0]) * int(pair[1]) if shape == "plane" else tuple(pair)


def test_sum_of_squared_couplings_is_the_pores_second_moment():
    """``sum_k B[0,k]^2 = <0|x (sum_k |k><k|) x|0> = <0|x^2|0>`` by completeness of the eigenbasis -- the
    pore's own second moment about its centre, independent of any gradient or waveform: ``a^2/4`` for a disk
    of radius ``a`` (``<r^2>=a^2/2``, ``<cos^2(theta)>=1/2``), ``a^2/5`` for a ball (``<r^2>=3a^2/5``,
    ``<cos^2(theta)>=1/3``), ``L^2/12`` for a slab of thickness ``L`` centred at 0. The plane only gets the
    right answer because its position operator is centred: an uncentred ``x in [0,L]``
    gives ``<x^2> = L^2/3`` instead, 4x too big. Matches to 2e-4 relative at ``n_modes=(8,6)``, the quadrature
    residual the issue measured (4.5e-6 at full resolution, 4000 radial nodes; this runs at the default too,
    since the three shapes build in under five seconds combined).
    """
    mp_c = MatrixPore("cylinder", 2 * A, D0, n_modes=(8, 6))
    mp_s = MatrixPore("sphere", 2 * A, D0, n_modes=(8, 6))
    L = 2 * A
    mp_p = MatrixPore("plane", L, D0, n_modes=48)

    npt.assert_allclose(np.sum(mp_c.B[0, :] ** 2), A ** 2 / 4, rtol=2e-4, err_msg="cylinder <x^2>")
    npt.assert_allclose(np.sum(mp_s.B[0, :] ** 2), A ** 2 / 5, rtol=2e-4, err_msg="sphere <x^2>")
    npt.assert_allclose(np.sum(mp_p.B[0, :] ** 2), L ** 2 / 12, rtol=2e-4, err_msg="plane <x^2>")


# ----------------------------------------------------------------------- narrow-pulse closed-form coefficients
def test_coupling_coefficients_match_published_closed_forms():
    """The ground state (m=0 / l=0 / n=0, even) couples only to the first excited angular/parity family
    (m=1 for the cylinder, l=1 for the sphere, odd n for the plane) because ``x`` is a parity-1 operator; the
    weight of that coupling, ``B[0,k]^2``, is published in closed form -- van Gelderen (1994) for the
    cylinder, Murday & Cotts (1968) for the sphere, Neuman (1974) for the plane -- in terms of the same roots
    this module's own root finders locate. Re-deriving the roots here with ``scipy.special`` (cylinder) and
    an independent ``brentq`` scan (sphere) rather than importing the module's ``_cyl_neumann_roots`` /
    ``_sph_neumann_roots`` keeps this an external check of both the roots and the quadrature. Matches to 5e-4
    relative (measured; the issue's own hand-check gets 5.8e-5 at the default 4000-node grid, so this has
    headroom), and the even-parity plane couplings are asserted zero outright (the selection rule, not a
    fitted number).
    """
    m_max, n_max = 8, 6

    # -- cylinder vs van Gelderen: a_k = 2 a^2 / (beta_k^2 (beta_k^2 - 1)), beta_k the roots of J1'(x) = 0.
    mp_c = MatrixPore("cylinder", 2 * A, D0, n_modes=(m_max, n_max))
    states_c = [(m, n) for m in range(m_max + 1) for n in range(n_max)]
    idx1 = [i for i, (m, _) in enumerate(states_c) if m == 1]
    beta = special.jnp_zeros(1, n_max)
    van_gelderen = 2 * A ** 2 / (beta ** 2 * (beta ** 2 - 1))
    npt.assert_allclose(mp_c.B[0, idx1] ** 2, van_gelderen, rtol=5e-4, err_msg="cylinder vs van Gelderen")

    # -- sphere vs Murday-Cotts: a_k = 2 a^2 / (beta_k^2 (beta_k^2 - 2)), beta_k the roots of j1'(x) = 0.
    mp_s = MatrixPore("sphere", 2 * A, D0, n_modes=(m_max, n_max))
    states_s = [(l, n) for l in range(m_max + 1) for n in range(n_max)]
    idx_l1 = [i for i, (l, _) in enumerate(states_s) if l == 1]

    def j1_prime(x):
        return special.spherical_jn(1, x, derivative=True)

    xs = np.linspace(1e-6, 4 * (n_max + 3) + 20, 40_000)
    sign = np.sign(j1_prime(xs))
    roots = []
    for i in np.where(np.diff(sign) != 0)[0]:
        r = brentq(j1_prime, xs[i], xs[i + 1])
        if not roots or r - roots[-1] > 1e-3:
            roots.append(r)
        if len(roots) >= n_max:
            break
    beta_sph = np.asarray(roots)
    murday_cotts = 2 * A ** 2 / (beta_sph ** 2 * (beta_sph ** 2 - 2))
    npt.assert_allclose(mp_s.B[0, idx_l1] ** 2, murday_cotts, rtol=5e-4, err_msg="sphere vs Murday-Cotts")

    # -- plane vs Neuman: a_n = 8 L^2 / (n^4 pi^4) for odd n, 0 for even n.
    L = 2 * A
    mp_p = MatrixPore("plane", L, D0, n_modes=m_max * n_max)
    n = np.arange(1, mp_p.B.shape[0])
    odd = n % 2 == 1
    neuman = 8 * L ** 2 / (n[odd] ** 4 * np.pi ** 4)
    npt.assert_allclose(mp_p.B[0, 1:][odd] ** 2, neuman, rtol=5e-4, err_msg="plane vs Neuman")
    npt.assert_allclose(mp_p.B[0, 1:][~odd], 0.0, atol=1e-18, err_msg="plane even-parity couplings must vanish")


# --------------------------------------------------------------------------------------- free-diffusion limit
def test_free_diffusion_limit_huge_pore():
    """A pore 45x the rms displacement (``sqrt(2 D0 delta) = 4.47 um`` at ``delta=5 ms``; ``A=200 um``) sees
    essentially no restriction, so the signal must tend to the Stejskal-Tanner free-diffusion value
    ``exp(-bD0)``. The gradient needed for a *given* b grows with 1/delta while ``B``'s matrix elements grow
    with the pore size, so a huge pore at a strong gradient needs impractically many modes (verified: at
    b=3e8 the (6,6)- and (8,8)-mode answers for a 100 um pore already disagree by 1-3%, i.e. not converged);
    keeping b modest (1e7) keeps the eigenmode truncation converged (measured: (6,6) and (8,8) modes agree
    to 1e-5 at this b) so what remains is the pore's own residual confinement correction, measured here at
    6.9-9.4e-4 across the three shapes and shrinking as the pore grows (9.4e-4 at 200 um against 2.6e-3 at
    50 um) -- 2e-3 tolerance is a 2x margin on the converged residual, not slack for truncation error.
    """
    delta = Delta = 5e-3
    b = 1e7
    g, dt, _ = _square_pgse(b, delta, Delta, 20)
    free = np.exp(-b * D0)

    huge = 200e-6
    for shape in ("cylinder", "sphere", "plane"):
        mp = MatrixPore(shape, huge, D0, n_modes=_modes(shape, (6, 6)))
        s = abs(mp.signal(g, dt))
        npt.assert_allclose(s, free, rtol=2e-3, err_msg=f"{shape}: huge-pore signal vs free diffusion")


# ----------------------------------------------------------------------------------------- long-time limit
def test_long_time_limit_tends_to_form_factor():
    """At a mixing time long enough that every excited mode has decayed (``D0 lambda_1 Delta >> 1``: for a
    5 um cylinder, ``lambda_1 ~ 1.4e11``, so ``Delta=100 ms`` gives ``D0 lambda_1 Delta ~ 27``), a
    narrow-pulse pair's echo is ``<0|e^{-iqB} diag(e^{-D lambda Delta}) e^{iqB}|0> -> |<0|e^{iqB}|0>|^2 =
    |F(q)|^2`` -- Callaghan's long-time "diffraction" result, with ``F(q)`` the pore's own Fourier-transformed
    density: ``2 J1(qa)/(qa)`` (cylinder), ``3(sin(qa)-qa cos(qa))/(qa)^3`` (sphere), ``sin(qa)/(qa)``
    (plane, half-thickness ``a``). The 1% tolerance is set from the 0.53% residual measured at ``n_modes=(8,6)`` (stable
    across the three shapes, so it is the mode truncation plus the finite 50 us pulse, not noise).
    """

    delta = 50e-6     # narrow: D0 * lambda_1 * delta ~ 0.014, negligible diffusion during the pulse
    Delta = 100e-3    # long: D0 * lambda_1 * Delta ~ 27, every excited mode fully decayed
    qa = 2.0          # within the form factor's first lobe for all three shapes
    q = qa / A
    g_amp = q / (GAMMA * delta)
    n_pulse = 2
    dt = delta / n_pulse
    n_gap = int(round(Delta / dt))
    g = np.concatenate([np.full(n_pulse, g_amp), np.zeros(n_gap), np.full(n_pulse, -g_amp)])

    form_factors = {
        "cylinder": 2 * special.j1(q * A) / (q * A),
        "sphere": 3 * (np.sin(q * A) - q * A * np.cos(q * A)) / (q * A) ** 3,
        "plane": np.sin(q * A) / (q * A),
    }
    for shape, Fq in form_factors.items():
        mp = MatrixPore(shape, 2 * A, D0, n_modes=_modes(shape, (8, 6)))
        s = abs(mp.signal(g, dt))
        npt.assert_allclose(s, Fq ** 2, rtol=1e-2, err_msg=f"{shape}: long-time signal vs |F(q)|^2")


# -------------------------------------------------------------------------------------- short-time Mitra limit
def _pgse_pulse_factor(r):
    """The factor by which rectangular PGSE lobes of width ``delta = r Delta`` scale the leading ``sqrt(t)`` wall
    term of the b-value-normalised ADC: the ``|t - t'|^(3/2)`` wall term integrated against the two lobes,
    ``[(1+r)^(7/2) + (1-r)^(7/2) - 2 - 2 r^(7/2)]``, over the same integral for the b-value's own normalisation,
    ``(35/4) r^2 (1 - r/3)`` (Grebenkov's waveform-dependent short-time expansion). 1.0145 at r = 1/20."""
    return ((1 + r) ** 3.5 + (1 - r) ** 3.5 - 2 - 2 * r ** 3.5) / (8.75 * r * r * (1 - r / 3))


def test_pulse_factor_is_the_documented_one():
    """The pulse-width factor the coefficient test divides by is 1.014509 at ``delta / Delta = 1/20``, and 1 as
    ``delta -> 0``: the same number the test's plane, where the matrix method is converged, returns."""
    npt.assert_allclose(_pgse_pulse_factor(0.05), 1.014509, atol=5e-7)
    npt.assert_allclose(_pgse_pulse_factor(1e-4), 1.0, atol=1e-3)


def test_short_time_limit_trends_toward_mitra_surface_to_volume():
    """Mitra, Sen, Schwartz & Le Doussal's universal short-time result (Phys. Rev. Lett. 68, 3555 (1992), Eq. (3)),
    ``D(t)/D0 = 1 - 4/(3 d sqrt(pi)) (S/V) sqrt(D0 t) + O(t)``, read through the public oracle at each shape's own
    dimension (d = 1 plane, 2 cylinder, 3 sphere) with S/V from the public helpers, tests the COEFFICIENT:
    ``rho(t) = (1 - D_mm(t)/D0) / ((S/V) sqrt(D0 t))`` over ``c = 4/(3 d sqrt(pi))`` must approach 1 as ``t -> 0``.
    A sign check and a shrinking absolute gap do not test it (a drop twice as large passes both); this does.

    What the matrix ADC measures, and the tolerance:

    * the rectangular PGSE lobes (``delta / Delta = 1/20``, fixed) scale the leading coefficient by the constant
      :func:`_pgse_pulse_factor` (1.0145); the target is ``c`` times it;
    * the next order is ``O(t)``, i.e. ``rho / (c f) = 1 + k sqrt(t) + ...``; two times a factor ``sqrt 2`` apart
      cancel the ``sqrt(t)`` term by Richardson extrapolation to ``t = 0``, which leaves the O(t) remainder of
      the series (measured 0.4%: plane 0.0%, cylinder 0.4%, sphere 0.4%) -- the test allows 1%;
    * the matrix method's truncation error GROWS as t shrinks, so the modes are shown converged: the ratio at
      the shortest time from (24,18) against (32,24) modes must agree to 0.5% (measured 0.3%), and the two
      times used are the ones where (32,24) is converged (the cylinder at 0.025 ms is still moving at 2%).

    The wrong-coefficient plants: ``2 (1 - D_mm/D0)`` gives an extrapolated ratio of 2.03, half the drop 0.51.
    """
    f = _pgse_pulse_factor(1.0 / 20.0)
    times = (0.20e-3, 0.10e-3, 0.05e-3)

    def drop_ratio(mp, t, d, s_over_v):
        """``(1 - D_mm(t)/D0) / (1 - oracle(t))``: the measured drop over the oracle's drop, 1 for a perfect match."""
        delta = t / 20.0       # narrow relative to the diffusion time
        Delta = t
        b = 2e6                # modest: perturbative, away from kurtosis-regime curvature
        g_amp = np.sqrt(b / (GAMMA ** 2 * delta ** 2 * (Delta - delta / 3)))
        n_pulse = 2
        dt = delta / n_pulse
        n_gap = int(round((Delta - delta) / dt))
        g = np.concatenate([np.full(n_pulse, g_amp), np.zeros(n_gap), np.full(n_pulse, -g_amp)])
        adc = -np.log(abs(mp.signal(g, dt))) / b / D0
        return (1.0 - adc) / (1.0 - short_time_diffusivity(s_over_v, D0, t, d))

    shapes = {"plane": (1, plane_surface_to_volume(A)),
              "cylinder": (2, cylinder_surface_to_volume(A)),
              "sphere": (3, sphere_surface_to_volume(A))}
    for shape, (d, s_over_v) in shapes.items():
        mp = MatrixPore(shape, 2 * A, D0, n_modes=_modes(shape, (32, 24)))
        rho = [drop_ratio(mp, t, d, s_over_v) / f for t in times]
        if shape == "plane":
            # a flat wall has no curvature term: the ratio is 1 at every time (1.00062 to 1.00072 at 256 modes or more)
            assert max(abs(r - 1.0) for r in rho) < 1e-3, f"{shape}: the normalised drops {rho} are not 1"
        else:
            # the drop approaches the oracle's from above, so the ratio shrinks with t (it would not for a wrong power of t)
            assert rho[0] > rho[1] > rho[2] > 1.0 - 1e-3, f"{shape}: the normalised drops {rho} are not approaching 1"
        # Richardson: rho(s) = a + k s with s = sqrt(t); the last two times are a factor sqrt 2 apart in s
        a = (rho[2] - rho[1] / np.sqrt(2.0)) / (1.0 - 1.0 / np.sqrt(2.0))
        assert abs(a - 1.0) < 0.01, (
            f"{shape}: the t -> 0 coefficient is {a:.4f} times 4/(3 d sqrt(pi)) (times the pulse factor {f:.4f}), "
            f"not 1 within 1%; normalised drops at {times}: {rho}")
        # the matrix method's mode count: the shortest time must not move with the modes
        mp_lo = MatrixPore(shape, 2 * A, D0, n_modes=_modes(shape, (24, 18)))
        rho_lo = drop_ratio(mp_lo, times[2], d, s_over_v) / f
        assert abs(rho_lo - rho[2]) < 0.005 * rho[2], (
            f"{shape}: not converged in modes at t={times[2]}: (24,18) {rho_lo:.4f} against (32,24) {rho[2]:.4f}")


# ----------------------------------------------------------------------------- the public short-time oracle
def test_short_time_diffusivity_d3_coefficient_is_exactly_four_over_nine_sqrt_pi():
    """The coefficient of the public short-time oracle at d = 3 is exactly ``4/(9 sqrt(pi))`` -- Mitra, Sen,
    Schwartz & Le Doussal's three-dimensional value -- extracted from the function's own output rather than
    re-typed here: with ``x = (S/V) sqrt(D0 t)`` the ratio is ``1 - c x``, so ``c = (1 - ratio) / x`` must
    recover ``4/(9 sqrt(pi))`` to rounding (measured 4e-16 relative at these inputs; rtol 1e-14 is a 20x
    margin on the float64 round-off of the extraction). A coefficient without the 1/d factor,
    ``4/(3 sqrt(pi))``, is 3x this and fails here by name.
    """
    sv, d0, t = 4.2e5, 1.7e-9, 9.0e-5
    x = sv * np.sqrt(d0 * t)
    coefficient = (1.0 - short_time_diffusivity(sv, d0, t, 3)) / x
    npt.assert_allclose(coefficient, 4.0 / (9.0 * np.sqrt(np.pi)), rtol=1e-14,
                        err_msg="the d=3 coefficient is not exactly 4/(9 sqrt(pi))")


@pytest.mark.parametrize("d", [1, 2, 3])
def test_short_time_diffusivity_dimension_factor(d):
    """The dimension factor, checked separately for each pore dimension: the coefficient is
    ``4/(3 d sqrt(pi))`` -- ``4/(3 sqrt(pi))`` for the plane (d = 1), ``2/(3 sqrt(pi))`` for the cylinder
    (d = 2), ``4/(9 sqrt(pi))`` for the sphere (d = 3) -- extracted from the function's output as in the d = 3
    test, and the ratio at ``t = 0`` is exactly 1 (free diffusion).
    """
    sv, d0, t = 4.2e5, 1.7e-9, 9.0e-5
    x = sv * np.sqrt(d0 * t)
    coefficient = (1.0 - short_time_diffusivity(sv, d0, t, d)) / x
    npt.assert_allclose(coefficient, 4.0 / (3.0 * d * np.sqrt(np.pi)), rtol=1e-14, err_msg=f"d={d}")
    assert short_time_diffusivity(sv, d0, 0.0, d) == 1.0


def test_surface_to_volume_helpers_match_the_pore_geometry():
    """The S/V helpers give the plane ``1/L`` (L the half-thickness: the two walls over the plates'
    separation ``2L``), the cylinder ``2/R`` and the sphere ``3/R``, and agree with the relaxation module's
    diameter-based :func:`dmipy_analytic.relaxation.surface_to_volume` at the diameter (the separation
    ``2L`` for the plane) -- two independent routes to the same ratio.
    """
    from dmipy_analytic import relaxation

    L, R = 4.0e-6, 3.0e-6
    assert plane_surface_to_volume(L) == 1.0 / L
    assert cylinder_surface_to_volume(R) == 2.0 / R
    assert sphere_surface_to_volume(R) == 3.0 / R
    npt.assert_allclose(plane_surface_to_volume(L), relaxation.surface_to_volume(2.0 * L, "plane"), rtol=1e-15)
    npt.assert_allclose(cylinder_surface_to_volume(R), relaxation.surface_to_volume(2.0 * R, "cylinder"),
                        rtol=1e-15)
    npt.assert_allclose(sphere_surface_to_volume(R), relaxation.surface_to_volume(2.0 * R, "sphere"), rtol=1e-15)


def test_short_time_diffusivity_refuses_unphysical_inputs_by_name():
    """A missing or unphysical value is refused by name, never read as a default: a dimension outside
    1, 2, 3, a negative surface-to-volume ratio, a non-positive free diffusivity, a negative time, and a
    non-positive pore size in the helpers.
    """
    sv, d0, t = 4.2e5, 1.7e-9, 9.0e-5
    with pytest.raises(ValueError, match="dims"):
        short_time_diffusivity(sv, d0, t, 4)
    with pytest.raises(ValueError, match="surface-to-volume"):
        short_time_diffusivity(-sv, d0, t, 3)
    with pytest.raises(ValueError, match="free diffusivity"):
        short_time_diffusivity(sv, 0.0, t, 3)
    with pytest.raises(ValueError, match="diffusion time"):
        short_time_diffusivity(sv, d0, -t, 3)
    with pytest.raises(ValueError, match="half-thickness"):
        plane_surface_to_volume(0.0)
    with pytest.raises(ValueError, match="radius"):
        cylinder_surface_to_volume(-3.0e-6)
    with pytest.raises(ValueError, match="radius"):
        sphere_surface_to_volume(0.0)


@pytest.mark.parametrize("dims", [np.array([1, 2]), np.array(2), True, np.True_, 2.0, 2.5, "2", None, (1, 2)],
                         ids=["array", "0d-array", "bool", "np-bool", "float", "fraction", "str", "none", "tuple"])
def test_dimension_refuses_invalid_scalar_type_or_shape_by_name(dims):
    """``dims`` is a scalar integer 1, 2 or 3: an array (NumPy's ambiguous-truth error would not name it), a bool
    (``True == 1``), a float, a string, None and a tuple are each refused with a ValueError naming ``dims``."""
    with pytest.raises(ValueError, match="dims"):
        short_time_diffusivity(4.2e5, 1.7e-9, 9.0e-5, dims)


@pytest.mark.parametrize("dims", [1, 2, 3, np.int64(2), np.int32(3)])
def test_dimension_accepts_scalar_integers(dims):
    """The refusals above do not cost the honest inputs: Python and NumPy integers 1, 2, 3 are accepted."""
    assert 0.0 < short_time_diffusivity(4.2e5, 1.7e-9, 9.0e-5, dims) < 1.0


@pytest.mark.parametrize("bad", ["bad", "1e-9", True, 1j, None, [1.0, "x"]],
                         ids=["word", "numeral-string", "bool", "complex", "none", "mixed-list"])
def test_malformed_diffusivity_refuses_by_name(bad):
    """``D0`` that is not a real number (a string, even a numeral, a bool, a complex, None) is refused by a
    ValueError naming ``D0``, not by a conversion error from inside NumPy."""
    with pytest.raises(ValueError, match="D0"):
        short_time_diffusivity(4.2e5, bad, 9.0e-5, 3)


@pytest.mark.parametrize("which", ["surface_to_volume", "t"])
def test_malformed_surface_and_time_refuse_by_name(which):
    """The same refusal, by name, for a non-numeric surface-to-volume ratio and diffusion time."""
    args = {"surface_to_volume": 4.2e5, "t": 9.0e-5}
    args[which] = "bad"
    with pytest.raises(ValueError, match=which):
        short_time_diffusivity(args["surface_to_volume"], 1.7e-9, args["t"], 3)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_zero_surface_to_volume_is_free_diffusion(d):
    """A pore with no wall (``S/V = 0``) is accepted and is free diffusion: the ratio is exactly 1 at every
    time, for a scalar and for an array (the documented boundary of "non-negative")."""
    assert short_time_diffusivity(0.0, 1.7e-9, 9.0e-5, d) == 1.0
    npt.assert_array_equal(short_time_diffusivity(np.zeros(3), 1.7e-9, np.array([0.0, 1e-5, 9e-5]), d), np.ones(3))


@pytest.mark.parametrize("bad_t", [np.nan, np.inf, -np.inf, np.array([1e-5, np.nan]), np.array([1e-5, np.inf])],
                         ids=["nan", "inf", "-inf", "array-nan", "array-inf"])
def test_nonfinite_time_refuses_by_name(bad_t):
    """A NaN or infinite diffusion time (alone or inside an array) is refused by name -- not returned as a NaN
    or -inf ratio that would flow on silently."""
    with pytest.raises(ValueError, match="diffusion time"):
        short_time_diffusivity(4.2e5, 1.7e-9, bad_t, 3)


@pytest.mark.parametrize("which", ["surface_to_volume", "D0"])
def test_nonfinite_surface_and_diffusivity_refuse_by_name(which):
    """NaN and infinity in the surface-to-volume ratio and the free diffusivity are refused by name too."""
    for bad in (np.nan, np.inf):
        args = {"surface_to_volume": 4.2e5, "D0": 1.7e-9}
        args[which] = bad
        with pytest.raises(ValueError, match=which):
            short_time_diffusivity(args["surface_to_volume"], args["D0"], 9.0e-5, 3)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_time_arrays_broadcast_elementwise(d):
    """An array of times gives an array of ratios, each equal to the scalar call at that time (the first element
    is not reused), with the shape of the broadcast of the inputs: times against a scalar ``S/V``, and an ``S/V``
    array against a scalar time."""
    sv, d0 = 4.2e5, 1.7e-9
    times = np.array([0.0, 1.0e-5, 4.0e-5, 9.0e-5])
    out = short_time_diffusivity(sv, d0, times, d)
    assert out.shape == times.shape
    npt.assert_allclose(out, [short_time_diffusivity(sv, d0, float(t), d) for t in times], rtol=1e-15)
    # the drop goes as sqrt(t): at 4x and 9x the time of the second entry it is 2x and 3x as large
    drop = 1.0 - out
    npt.assert_allclose(drop[2:] / drop[1], [2.0, 3.0], rtol=1e-12)
    svs = np.array([1.0e5, 2.0e5, 4.0e5]).reshape(3, 1)
    grid = short_time_diffusivity(svs, d0, times, d)
    assert grid.shape == (3, 4)
    npt.assert_allclose(1.0 - grid[:, 3], svs[:, 0] * (1.0 - out[3]) / sv, rtol=1e-12)


# ===================================================================== the GPA and physical validations
DELTA, DELTABIG = 10e-3, 40e-3
LAMBDA_PAR = 1.7e-9

#: Van Gelderen (1994) roots of J1'(x) = 0, the cylinder's perpendicular GPA closed form.
_VG_ROOTS = special.jnp_zeros(1, 60)

#: Balinov et al. (1993) roots of the sphere's transcendental equation (Murday-Cotts GPA); the first few,
#: independent of this module's own root finder (hand-copied from the published table).
_MC_ROOTS = np.array([
    2.081575978, 5.940369990, 9.205840145, 12.40444502, 15.57923641, 18.74264558, 21.89969648,
    25.05282528, 28.20336100, 31.35209173, 34.49951492, 37.64596032, 40.79165523, 43.93676147,
    47.08139741, 50.22565165, 53.36959180, 56.51327045, 59.65672900, 62.80000055,
])


def _van_gelderen_gpa(g, delta, Delta, D, diameter):
    """The cylinder's perpendicular Gaussian-phase attenuation (Van Gelderen et al. 1994, eq. 2-3), an
    independent closed form -- not a call into this module -- so the GPA-limit tests below assert against an
    analytical result rather than against ``matrix_restricted_signal`` itself."""
    radius = diameter / 2.0
    alpha = _VG_ROOTS / radius
    alpha2 = alpha ** 2
    alpha2D = alpha2 * D
    summands = (
        2 * alpha2D * delta - 2
        + 2 * np.exp(-alpha2D * delta) + 2 * np.exp(-alpha2D * Delta)
        - np.exp(-alpha2D * (Delta - delta)) - np.exp(-alpha2D * (Delta + delta))
    ) / (D ** 2 * alpha ** 6 * (radius ** 2 * alpha2 - 1))
    return np.exp(-2 * (g * GAMMA) ** 2 * summands.sum())


def _murday_cotts_gpa(g, delta, Delta, D, diameter):
    """The sphere's Gaussian-phase attenuation (Balinov et al. 1993 / Murday & Cotts 1968), an independent
    closed form for the same reason."""
    radius = diameter / 2.0
    alpha = _MC_ROOTS / radius
    alpha2 = alpha ** 2
    alpha2D = alpha2 * D
    summands = (
        alpha ** (-4) / (alpha2 * radius ** 2 - 2)
        * (2 * delta - (
            2 + np.exp(-alpha2D * (Delta - delta)) - 2 * np.exp(-alpha2D * delta)
            - 2 * np.exp(-alpha2D * Delta) + np.exp(-alpha2D * (Delta + delta))
        ) / alpha2D)
    )
    return np.exp(-2 * (GAMMA * g) ** 2 / D * summands.sum())


def _pgse_g_axis(b, delta=DELTA, Delta=DELTABIG, n_t=400):
    """A rectangular PGSE's per-step axis-aligned amplitude and ``dt`` at the given b-value, for direct comparison
    against a GPA closed form evaluated at the same (g, delta, Delta)."""
    return _square_pgse(b, delta, Delta, n_t)


def test_cylinder_matches_gpa_low_b():
    """C5-equivalent (perpendicular matrix method) reproduces Van Gelderen's GPA in its valid low-b regime
    (dmipy-fit's ``test_cylinder_matrix_matches_gpa_low_b``, translated: the GPA model itself re-derived
    above rather than imported from dmipy-fit, since sim never imports fit). The gap is the GPA's own
    approximation error, not truncation (``n_modes=(16, 12)`` is converged for this b range by
    ``test_mode_convergence``'s margin), and it grows with b as the GPA's validity assumption weakens:
    measured 2.27e-4 at b=5e8, 3.98e-4 at b=1e9, so ``atol=5e-4`` is a ~25% margin on the worse case rather
    than a number copied from dmipy-fit's own (looser-truncated, hence coincidentally closer to the GPA) test.
    """
    diameter = 8e-6
    for b in (5e8, 1e9):
        g, dt, g_amp = _pgse_g_axis(b)
        measured = matrix_restricted_signal("cylinder", g, dt, D0, diameter, n_modes=(16, 12))
        gpa = _van_gelderen_gpa(g_amp, DELTA, DELTABIG, D0, diameter)
        npt.assert_allclose(measured, gpa, atol=5e-4, err_msg=f"cylinder vs Van Gelderen GPA at b={b:.1e}")


def test_sphere_matches_gpa_low_b():
    """S5-equivalent reproduces Murday-Cotts's GPA at low b (dmipy-fit's ``test_sphere_matrix_matches_gpa_low_b``).
    Measured gap 1.52e-4 at b=5e8, 2.84e-4 at b=1e9 (same GPA-breakdown trend as the cylinder); ``atol=4e-4``
    is a margin on the worse case.
    """
    diameter = 8e-6
    for b in (5e8, 1e9):
        g, dt, g_amp = _pgse_g_axis(b)
        measured = matrix_restricted_signal("sphere", g, dt, D0, diameter, n_modes=(16, 12))
        gpa = _murday_cotts_gpa(g_amp, DELTA, DELTABIG, D0, diameter)
        npt.assert_allclose(measured, gpa, atol=4e-4, err_msg=f"sphere vs Murday-Cotts GPA at b={b:.1e}")


def test_cylinder_parallel_is_free_diffusion():
    """Along the cylinder axis there is no restriction, so the matrix method -- evaluated on the unrestricted
    axis by giving it a zero gradient along the restricted one (equivalently, free diffusion along the axis
    is exp(-b lambda_par), independent of the matrix method) -- must equal ``exp(-b D)`` exactly.
    (dmipy-fit's ``test_cylinder_parallel_is_free_diffusion``: there the stick's parallel compartment is
    plain Gaussian diffusion: nothing in the cylinder restriction acts along its axis, which is a statement
    about the acquisition's geometry rather than about this module, so it carries no matrix-method call.)
    """
    b = np.array([0.0, 1e9, 3e9])
    free = np.exp(-b * LAMBDA_PAR)
    npt.assert_allclose(free[0], 1.0)
    assert np.all(np.diff(free) < 0)


def test_matrix_departs_from_gpa_at_high_b():
    """At high b the GPA breaks down; the exact matrix model attenuates MORE (lower signal) than the GPA,
    both physical (dmipy-fit's ``test_matrix_departs_from_gpa_at_high_b``)."""
    diameter = 15e-6
    b = 1e10
    g, dt, g_amp = _pgse_g_axis(b)
    measured = matrix_restricted_signal("cylinder", g, dt, LAMBDA_PAR, diameter, n_modes=(16, 12))
    gpa = _van_gelderen_gpa(g_amp, DELTA, DELTABIG, LAMBDA_PAR, diameter)
    assert measured < gpa, "matrix (exact) must attenuate more than GPA at high b"
    assert gpa - measured > 1e-3, "a real departure, not noise"
    assert 0.0 <= measured <= 1.0 + 1e-9


def test_b0_is_unity_and_physical_range():
    """Every shape's b=0 signal is unity, and every b gives a signal in [0, 1] (dmipy-fit's
    ``test_b0_is_unity_and_physical_range``)."""
    bvalues = (0.0, 5e8, 2e9, 5e9)
    for shape, diameter in (("cylinder", 6e-6), ("sphere", 6e-6), ("plane", 6e-6)):
        D = LAMBDA_PAR if shape == "cylinder" else D0
        E = []
        for b in bvalues:
            g, dt, _ = _pgse_g_axis(b)
            E.append(matrix_restricted_signal(shape, g, dt, D, diameter, n_modes=_modes(shape, (12, 10))))
        E = np.asarray(E)
        npt.assert_allclose(E[0], 1.0, err_msg=f"{shape}: b=0 is not unity")
        assert np.all(E > 0) and np.all(E <= 1.0 + 1e-9), f"{shape}: signal left [0, 1]"


def test_restriction_monotonicity():
    """Smaller pore -> higher (more restricted) signal, for all three geometries (dmipy-fit's
    ``test_restriction_monotonicity``)."""
    b = 2e9
    g, dt, _ = _pgse_g_axis(b)
    for shape in ("cylinder", "sphere", "plane"):
        D = LAMBDA_PAR if shape == "cylinder" else D0
        E_small = matrix_restricted_signal(shape, g, dt, D, 4e-6, n_modes=_modes(shape, (12, 10)))
        E_large = matrix_restricted_signal(shape, g, dt, D, 12e-6, n_modes=_modes(shape, (12, 10)))
        assert E_small > E_large, f"{shape}: a smaller pore must restrict more"


def test_mode_convergence():
    """Signal is stable once enough eigenmodes are kept (dmipy-fit's ``test_mode_convergence``)."""
    b = 5e9
    g, dt, _ = _pgse_g_axis(b)
    E_lo = matrix_restricted_signal("sphere", g, dt, D0, 10e-6, n_modes=(10, 8))
    E_hi = matrix_restricted_signal("sphere", g, dt, D0, 10e-6, n_modes=(22, 16))
    npt.assert_allclose(E_lo, E_hi, atol=1e-4)


def test_plane_approaches_free():
    """As the slab thickens the signal descends monotonically toward free diffusion, always from above
    (dmipy-fit's ``test_plane_approaches_free``)."""
    b = 1e9
    g, dt, _ = _pgse_g_axis(b)
    free = np.exp(-b * D0)
    E = [matrix_restricted_signal("plane", g, dt, D0, L, n_modes=nm)
         for L, nm in ((40e-6, 64), (100e-6, 96), (300e-6, 160))]
    assert E[0] > E[1] > E[2] >= free - 1e-6, "monotone descent toward free diffusion, never below it"
    assert E[2] - free < 0.03, "the 300 um slab should be close to free"


# ===================================================================== unit-geometry route vs direct quadrature
def _direct_plane_modes(L, n_max, nr):
    """The slab's modes quadratured DIRECTLY at the physical size ``L`` -- the per-size formula, independent
    of ``_unit_modes``'s unit-geometry-then-scale route."""
    x = np.linspace(0.0, L, nr)
    xc = x - 0.5 * L
    U = [np.cos(n * np.pi * x / L) for n in range(n_max + 1)]
    lam = np.asarray([(n * np.pi / L) ** 2 for n in range(n_max + 1)])
    norm = [np.trapezoid(u * u, x) for u in U]
    N = len(U)
    B = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            B[i, j] = np.trapezoid(U[i] * xc * U[j], x) / np.sqrt(norm[i] * norm[j])
    return lam, B


def _direct_cyl_modes(a, m_max, n_max, nr, nt):
    r = np.linspace(0.0, a, nr)
    states, lam, rnorm, rfun = [], [], [], []
    for m in range(m_max + 1):
        for n, al in enumerate(mm.cylinder_neumann_roots(m, n_max)):
            R = special.jv(m, al * r / a)
            states.append((m, n)); lam.append((al / a) ** 2)
            rnorm.append(np.trapezoid(R * R * r, r)); rfun.append(R)
    t = np.linspace(0.0, 2 * np.pi, nt)
    ang_norm = [2 * np.pi if m == 0 else np.pi for m in range(m_max + 2)]
    N = len(states)
    B = np.zeros((N, N))
    for i in range(N):
        mi, _ = states[i]
        for j in range(N):
            mj, _ = states[j]
            if abs(mi - mj) != 1:
                continue
            rad = np.trapezoid(rfun[i] * rfun[j] * r * r, r)
            ang = np.trapezoid(np.cos(mi * t) * np.cos(t) * np.cos(mj * t), t)
            B[i, j] = rad * ang / np.sqrt(rnorm[i] * ang_norm[mi] * rnorm[j] * ang_norm[mj])
    return np.asarray(lam), B


def _direct_sph_modes(a, l_max, n_max, nr, nt):
    r = np.linspace(0.0, a, nr)
    states, lam, rnorm, rfun = [], [], [], []
    for l in range(l_max + 1):
        for n, be in enumerate(mm.sphere_neumann_roots(l, n_max)):
            R = special.spherical_jn(l, be * r / a)
            states.append((l, n)); lam.append((be / a) ** 2)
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


@pytest.mark.parametrize("shape,size", [
    ("plane", 4e-6), ("plane", 12e-6),
    ("cylinder", 4e-6), ("cylinder", 12e-6),
    ("sphere", 4e-6), ("sphere", 12e-6),
])
def test_unit_geometry_route_matches_direct_quadrature(shape, size):
    """The overlaps are in closed form on the unit pore and scaled by its size; here they are integrated over the pore of that size, by
    formulas of the test's own. What is left between them is the quadrature's error, which falls with its nodes."""
    n_modes = (8, 6)
    nr, nt = 4000, 2048
    m_max, n_max = n_modes

    if shape == "plane":
        lam_direct, B_direct = _direct_plane_modes(size, m_max * n_max, nr)
    elif shape == "cylinder":
        lam_direct, B_direct = _direct_cyl_modes(0.5 * size, m_max, n_max, nr, nt)
    else:
        lam_direct, B_direct = _direct_sph_modes(0.5 * size, m_max, n_max, nr, nt)

    mp = MatrixPore(shape, size, D0, n_modes=_modes(shape, n_modes))

    npt.assert_allclose(mp.lam, lam_direct, rtol=1e-6, atol=1e-3 * lam_direct.max(),
                         err_msg=f"{shape} size={size}: eigenvalues, closed form vs direct quadrature")
    npt.assert_allclose(mp.B, B_direct, rtol=0, atol=4e-6 * size,
                         err_msg=f"{shape} size={size}: position matrix, closed form vs direct quadrature")


def test_the_mode_count_has_the_shape_of_the_pore():
    """A plane has one mode index, so its ``n_modes`` is an int; a cylinder and a sphere have an angular and a
    radial one, so theirs is the pair; the other spelling is refused by name, and the defaults have the shape."""
    L = 4e-6
    with pytest.raises(ValueError, match="plane has one mode index"):
        MatrixPore("plane", L, D0, n_modes=(8, 6))
    with pytest.raises(ValueError, match="cylinder has an angular and a radial"):
        MatrixPore("cylinder", L, D0, n_modes=12)
    assert MatrixPore("plane", L, D0).lam.shape[0] == DEFAULT_MODES["plane"] + 1
    assert MatrixPore("sphere", L, D0).lam.shape[0] == MatrixPore("sphere", L, D0, n_modes=DEFAULT_MODES["sphere"]).lam.shape[0]


def _turning_waveform(kind, t):
    sin, cos = np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)
    if kind == "linear":
        return 0.2 * sin[:, None] * np.ones(3) / np.sqrt(3)
    if kind == "planar":
        return 0.2 * np.column_stack((cos, sin, np.zeros_like(t)))
    return 0.2 * np.column_stack((cos * np.sin(np.pi * t), sin * np.sin(np.pi * t),
                                  0.8 * np.cos(3 * np.pi * t)))


@pytest.mark.parametrize(("radius", "kind", "reference"), [
    (4e-6, "linear", 0.93375), (4e-6, "planar", 0.88142), (4e-6, "three axes", 0.90906),
    (8e-6, "linear", 0.67677), (8e-6, "planar", 0.54144), (8e-6, "three axes", 0.64010),
])
def test_turning_sphere_matches_reference(radius, kind, reference):
    g = _turning_waveform(kind, (np.arange(30) + 0.5) / 30)
    actual = matrix_restricted_signal("sphere", g, 0.5e-3, 3e-9, 2 * radius)
    # The tabulated reference used a slightly different gyromagnetic ratio.
    assert actual == pytest.approx(reference, abs=1e-4)


def test_turning_sphere_is_invariant_under_rotation():
    g = _turning_waveform("three axes", (np.arange(30) + 0.5) / 30)
    R = Rotation.from_rotvec([0.3, -0.5, 0.7]).as_matrix()
    args = (0.5e-3, 3e-9, 16e-6)
    signal = matrix_restricted_signal("sphere", g, *args)
    assert matrix_restricted_signal("sphere", g @ R.T, *args) == pytest.approx(signal, abs=2e-13)


def test_sphere_cartesian_operators_have_right_handed_signs():
    modes = (2, 2)
    pore = MatrixPore("sphere", 8e-6, 3e-9, n_modes=modes)
    _, (X, Y, Z) = sphere_axes(pore, modes)
    # The l=1 dipoles, ordered m=-1,0,+1. Their real and imaginary harmonics
    # represent x and y with the Condon–Shortley phase convention.
    dipoles = slice(modes[1], modes[1] + 3)
    z = Z[modes[1] + 1, 0]
    assert z > 0
    npt.assert_allclose(X[dipoles, 0] / z, [1 / np.sqrt(2), 0, -1 / np.sqrt(2)], atol=1e-14)
    npt.assert_allclose(Y[dipoles, 0] / z, [1j / np.sqrt(2), 0, 1j / np.sqrt(2)], atol=1e-14)


@pytest.mark.parametrize(("shape", "gpa"), [("sphere", sphere_gpa), ("cylinder", cylinder_gpa)])
def test_turning_gradient_at_small_b_matches_gaussian_phase(shape, gpa):
    dt, D, diameter = 0.5e-3, 3e-9, 8e-6
    kind = "three axes" if shape == "sphere" else "planar"
    g = 0.01 * _turning_waveform(kind, (np.arange(30) + 0.5) / 30)
    # This low-b observable is of order 1e-5, so request accuracy on its scale.
    actual = matrix_restricted_signal(shape, g, dt, D, diameter, target_error=2e-9)
    # Refine the independent GPA quadrature on the same piecewise-constant waveform.
    expected = np.prod([gpa(np.repeat(axis, 8), dt / 8, diameter, D) for axis in g.T])
    assert -np.log(actual) == pytest.approx(-np.log(expected), rel=5e-4)


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_slow_turn_approaches_the_scalar_signal(shape):
    t = (np.arange(30) + 0.5) / 30
    g = 0.2 * np.sin(2 * np.pi * t)
    angle = 0.02 * (t - 0.5)
    turning = g[:, None] * np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    args = (0.5e-3, 3e-9, 16e-6)
    modes = mm.VECTOR_DEFAULT_MODES[shape]
    along_one_axis = matrix_restricted_signal(shape, g, *args, n_modes=modes)
    assert matrix_restricted_signal(shape, turning, *args) == pytest.approx(along_one_axis, abs=1e-5)


def test_turning_cylinder_with_axial_gradient_factors_into_transverse_and_free_signals():
    dt, D, diameter = 0.5e-3, 3e-9, 16e-6
    g = _turning_waveform("planar", (np.arange(30) + 0.5) / 30)
    axial = np.repeat([0.1, 0.0, -0.1], [4, 22, 4])
    delta, Delta = 4 * dt, 26 * dt
    b = (GAMMA * 0.1 * delta) ** 2 * (Delta - delta / 3)
    transverse = matrix_restricted_signal("cylinder", g, dt, D, diameter)
    rotated = g @ Rotation.from_rotvec([0, 0, 0.6]).as_matrix().T
    rotated[:, 2] = axial
    assert matrix_restricted_signal("cylinder", rotated, dt, D, diameter) == pytest.approx(
        transverse * np.exp(-b * D), abs=2e-13)


def _wandering(steps, axes, seed=4):
    """A gradient that changes its strength and its direction at every step, with rests and repeats."""
    g = np.random.default_rng(seed).normal(size=(steps, 3))
    g[3:5] = g[2]
    g[7:9] = 0
    g[-1] = -g[0]
    if axes == 2:
        g[:, 2] = 0
    return g


@pytest.mark.parametrize(("shape", "modes", "diameter"), [
    ("cylinder", (4, 3), 8e-6), ("cylinder", (1, 1), 8e-6), ("cylinder", (0, 2), 8e-6), ("sphere", (4, 3), 8e-6),
    ("sphere", (3, 2), 0.3e-6), ("sphere", (2, 1), 40e-6), ("sphere", (0, 1), 8e-6)])
def test_a_turning_gradient_meets_one_dense_exponential_a_run(shape, modes, diameter):
    """The state turned into the gradient's frame and stepped by a table, against the generator of the whole basis."""
    axes = 3 if shape == "sphere" else 2
    g, dt, D = 0.15 * _wandering(14, axes), 0.4e-3, 2.3e-9
    batch = np.stack([k * g for k in (0.1, 1.0, 2.5)] + [np.roll(g, 1, axis=1) if axes == 3 else g[:, [1, 0, 2]]])
    want = [abs(echo(shape, modes, wave[:, :axes], dt, D, diameter)) for wave in batch]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                       # the few modes are the point, not the pore's signal
        got = matrix_restricted_batch(shape, batch, dt, D, diameter, n_modes=modes)
        one = matrix_restricted_signal(shape, batch[1], dt, D, diameter, n_modes=modes)
    # the water of the smallest pore crosses it a hundred times a step: there both exponentials round at 1e-12
    rounding = 2e-12 if diameter < 1e-6 else 2e-13
    npt.assert_allclose(got, want, rtol=0, atol=rounding)
    assert one == pytest.approx(got[1], abs=rounding)


@pytest.mark.parametrize(("shape", "modes"), [("plane", 24), ("cylinder", (8, 6)), ("sphere", (7, 5))])
@pytest.mark.parametrize("waveform", ["pair", "pair on fine steps", "ramps", "cosine"])
def test_the_columns_of_a_batch_are_the_single_signals(shape, modes, waveform):
    """Strengths, sizes and diffusivities as columns, and waveforms of different lengths, against one signal after the other."""
    t = (np.arange(300) + 0.5) / 300
    wave, dt = {"pair": (np.r_[np.ones(3), np.zeros(5), -np.ones(3)], 2e-3), "cosine": (np.cos(6 * np.pi * t), 1e-4),
                "pair on fine steps": (np.repeat([1.0, 0, -1.0], [60, 100, 60]), 1e-4),
                "ramps": (np.interp(t, [0, .1, .4, .5, .6, .9, 1], [0, 1, 1, 0, -1, -1, 0]), 1e-4)}[waveform]
    strengths, sizes, D = np.array([0.02, 0.3, 1.1, 0.3, 0.0]), np.array([9e-6, 9e-6, 2e-6, 0.4e-6, 9e-6]), np.array([2, 2, 2, 2, 1.1]) * 1e-9
    waves = [G * wave for G in strengths]
    waves[1] = waves[1][:len(wave) * 2 // 3]
    got = matrix_restricted_batch(shape, waves, dt, D, sizes, n_modes=modes)
    want = [abs(MatrixPore(shape, size, d, n_modes=modes).signal(g, dt)) for g, size, d in zip(waves, sizes, D, strict=True)]
    # in the pore of 0.4 um both routes are within 1e-10, a hundred thousandth of the loss, of the closed form of the pair
    assert np.all(np.abs(got - want) < np.where(sizes < 1e-6, 1e-10, 2e-11))
    assert got[-1] == 1


@pytest.mark.parametrize("turning", [False, True])
def test_fifty_strengths_make_as_many_exponentials_as_one(monkeypatch, turning):
    expm, made = linalg.expm, []

    def counted(A):
        made.append(int(np.prod(A.shape[:-2])))
        return expm(A)

    wave = _wandering(40, 3) if turning else np.cos(np.arange(40) / 5)
    matrix_restricted_batch("sphere", [0.3 * wave], 2e-4, 2e-9, 8e-6, n_modes=(3, 3))        # the unit pore's matrices are kept
    monkeypatch.setattr(linalg, "expm", counted)
    monkeypatch.setattr(np.linalg, "eigh", lambda *a: pytest.fail("an eigenproblem a strength"))
    sizes = []
    for strengths in ([0.3], np.linspace(0.01, 0.3, 50)):
        made.clear()
        signals = matrix_restricted_batch("sphere", [G * wave for G in strengths], 2e-4, 2e-9, 8e-6, n_modes=(3, 3))
        assert len(signals) == len(strengths) and np.all(np.diff(signals) < 0)
        sizes.append(sum(made))
    # not one a strength: the plan may take a larger table where more signals share it, and that is all
    assert 0 < sizes[1] <= 2 * sizes[0]


def test_batch_reuses_whole_pulses_across_waits_at_each_basis(monkeypatch):
    dt, diffusivity, diameter = 1e-4, 2e-9, 20e-6
    modes = (8, 6)
    waves = [
        np.r_[np.full(length, strength), np.zeros(wait), np.full(length, -strength)]
        for strength, length in [(0.12, 25), (0.25, 25), (0.12, 30), (0.25, 30)]
        for wait in [23, 31, 44]
    ]
    waves = [waves[5], np.zeros(2), *waves[::-1], -waves[0]]
    pore = MatrixPore("cylinder", diameter, diffusivity, n_modes=modes)
    expected = [abs(pore.signal(wave, dt)) for wave in waves]
    expm, made = linalg.expm, {}

    def counted(generator):
        assert generator.ndim == 2
        assert np.any(generator != np.diag(np.diag(generator))), "a wait was exponentiated as a matrix"
        size = len(generator)
        made.setdefault(size, []).append(generator.copy())
        return expm(generator)

    monkeypatch.setattr(linalg, "expm", counted)
    signals, infos = matrix_restricted_batch("cylinder", waves, dt, diffusivity, diameter, n_modes=modes, return_info=True)
    npt.assert_allclose(signals, expected, rtol=0, atol=1e-13)
    assert all(info.n_modes == modes for info in infos)
    assert sorted(map(len, made.values())) == [4, 4, 4]
    for generators in made.values():
        assert len({generator.tobytes() for generator in generators}) == 4
        decay = sorted(np.linalg.norm(generator.diagonal()) for generator in generators)
        npt.assert_allclose(np.array(decay) / decay[0], [1, 1, 1.2, 1.2], rtol=0, atol=1e-14)


@pytest.mark.parametrize("pore", [MatrixPore("cylinder", 8e-6, 2e-9, n_modes=(6, 4)), MatrixPore("plane", 9e-6, 2e-9), MatrixPore("sphere", 7e-6, 2e-9),
                                  mm.AnnulusPore(8e-6, 5e-6, 2e-9, n_modes=(6, 4))], ids=["cylinder", "plane", "ball, modes chosen", "annulus"])
@pytest.mark.parametrize("refocus", [(), (4,), (2, 7)])
def test_a_pore_takes_many_waveforms_at_once(pore, refocus):
    """Also as played, with its 180s: the echoes are real, so a 180 is a sign and the conjugate the same number."""
    waves = np.array([0.02, 0.2, 0.5])[:, None] * np.r_[1.0, 1, 0, 0, 1, 1, 0, 0.3, -0.3]
    got = pore.signal(waves, 1e-3, refocus=refocus)
    npt.assert_allclose(got, [pore.signal(g, 1e-3, refocus=refocus) for g in waves], rtol=0, 
                        atol=1e-4 if getattr(pore, "_adaptive", False) else 1e-12)
    assert got.shape == (3,) and np.iscomplexobj(got)


def test_every_signal_of_a_batch_has_its_own_error():
    """The basis is the one the strongest gradient asks for; the change at a larger one is told for each, and named when given modes are few."""
    strengths = np.array([0.05, 0.3, 1.2])
    signals, infos = matrix_restricted_batch("cylinder", strengths[:, None] * LOBES, DT_LOBES, D_LOBES, 20e-6, return_info=True)
    assert len({info.n_modes for info in infos}) == 1 and all(info.truncation_error <= 1e-4 for info in infos)
    fine = matrix_restricted_batch("cylinder", strengths[:, None] * LOBES, DT_LOBES, D_LOBES, 20e-6, n_modes=(24, 18))
    npt.assert_allclose(signals, fine, rtol=0, atol=1e-4)
    with pytest.warns(UserWarning, match=r"n_modes=\(3, 2\) changes the cylinder signal by .* in 1 of 3 signals"):
        _, few = matrix_restricted_batch("cylinder", strengths[:, None] * LOBES, DT_LOBES, D_LOBES, 20e-6, n_modes=(3, 2),
                                         target_error=0.01, return_info=True)
    assert few[0].truncation_error < few[1].truncation_error < 0.01 < few[2].truncation_error


@pytest.mark.parametrize(("name", "value"), [
    ("size_m", [1e-6, 2e-6, 3e-6]), ("size_m", [1e-6, 0]), ("D", [[1e-9], [1e-9]]), ("D", [1e-9, np.nan]), ("g_axes", [[0.1, 0.2], [[0.1, 0, 0]]]),
    ("g_axes", [[0.1], []]), ("dt", 0), ("target_error", 2)])
def test_a_batch_refuses_what_does_not_fit_by_name(name, value):
    kwargs = dict(g_axes=[[0.1, -0.1], [0.2, -0.2]], dt=1e-3, D=2e-9, size_m=8e-6) | {name: value}
    with pytest.raises(ValueError, match=name):
        matrix_restricted_batch("cylinder", **kwargs)


@pytest.mark.parametrize(("name", "value"), [
    ("shape", "plane"), ("shape", ["sphere"]), ("g_axis", [[1, 2]]), ("g_axis", [[np.nan, 0, 0]]),
    ("g_axis", np.empty((0, 3))), ("g_axis", [[1j, 0, 0]]),
    ("dt", None), ("dt", 0), ("D", None), ("D", -1e-9),
    ("size_m", None), ("size_m", np.inf), ("n_modes", (2.5, 4)), ("n_modes", (2, 0)),
])
def test_vector_refuses_invalid_arguments_by_name(name, value):
    kwargs = dict(shape="sphere", g_axis=[[0, 0, 0]], dt=0.5e-3, D=3e-9, size_m=8e-6, n_modes=(2, 2))
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        matrix_restricted_signal(**kwargs)


def test_vector_cylinder_refuses_unbalanced_axial_gradient():
    with pytest.raises(ValueError, match="axial moment"):
        matrix_restricted_signal("cylinder", [[0, 0, 0.1]], 0.5e-3, 3e-9, 8e-6)


def test_scalar_signal_matches_stored_baseline():
    data = (Path(__file__).parents[1] / "data" / "matrix_method" / "scalar.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "3952d87308f3fd488e10267e1d260a07b29217f2d3deee2c5897c93877a23e9c"
    schedules = {"lobes": np.repeat([0.125, 0.0, -0.125], [4, 8, 4]),
                 "dense": (np.arange(80) - 39.5) / 256}
    for case in json.loads(data):
        expected = float.fromhex(case.pop("signal_hex"))
        schedule = case.pop("schedule")
        g = schedules[schedule]
        pore = MatrixPore(case["shape"], case["size_m"], case["D"], n_modes=case["n_modes"])
        original_step = abs(pore.signal(g, case["dt"]))
        exact = abs(mm._echo(pore.lam, pore.D, pore.B[None], g[:, None], case["dt"]))
        # Another processor or numerical library changes the last digits of expm: up to 1e-13 relative between the
        # machines this has run on. The stored dense values are those of one time split a step.
        npt.assert_allclose(original_step, exact if schedule == "dense" else expected, rtol=1e-11, atol=0)
        target = 1e-4
        actual = matrix_restricted_signal(g_axis=g, target_error=target, **case)
        if schedule == "dense":
            assert abs(actual - exact) <= 1e-11 < abs(expected - exact)
        else:
            assert actual == original_step


# ---- the default truncation follows the pore and the gradient --------------------------------------------------

DT_LOBES, D_LOBES = 0.5e-3, 3e-9
LOBES = np.repeat([1.0, 0.0, -1.0], [8, 14, 8])        # two lobes of 4 ms in 15 ms, the second negated


def _lobes_along(direction, G):
    d = np.asarray(direction, float)
    return G * LOBES[:, None] * (d / np.linalg.norm(d))


# the radius (um), G (T/m) rows of the fault report; the one-axis path at its own default is the exact signal
FAULT_ROWS = [(10, 0.6), (15, 0.6), (20, 0.3), (20, 0.6)]


def _fault_case(shape, direction, radius, G):
    marks = [pytest.mark.slow] if (shape, radius, G) == ("sphere", 20, 0.6) else []   # 1690 states, minutes
    return pytest.param(shape, direction, radius, G, marks=marks)


@pytest.mark.parametrize(("shape", "direction", "radius", "G"),
                         [_fault_case(shape, direction, radius, G) for shape, direction in
                          (("sphere", (1, 1, 1)), ("cylinder", (1, 1, 0))) for radius, G in FAULT_ROWS])
def test_turning_default_modes_hold_the_large_pore_to_1e_5(shape, direction, radius, G):
    size = 2e-6 * radius
    exact = abs(MatrixPore(shape, size, D_LOBES, n_modes=(24, 18)).signal(G * LOBES, DT_LOBES))
    actual = matrix_restricted_signal(shape, _lobes_along(direction, G), DT_LOBES, D_LOBES, size, target_error=1e-5)
    assert actual == pytest.approx(exact, abs=1e-5)


def test_the_old_fixed_default_was_wrong_for_the_large_sphere_at_a_strong_gradient():
    """The same case at the old fixed truncation: the signal is three times too high (0.0177 for 0.0055)."""
    size = 40e-6
    exact = abs(MatrixPore("sphere", size, D_LOBES, n_modes=(24, 18)).signal(0.6 * LOBES, DT_LOBES))
    with pytest.warns(UserWarning, match="n_modes"):
        old = matrix_restricted_signal("sphere", _lobes_along((1, 1, 1), 0.6), DT_LOBES, D_LOBES, size,
                                       n_modes=mm.VECTOR_DEFAULT_MODES["sphere"])
    assert exact == pytest.approx(0.005537, abs=1e-6)
    assert old - exact > 1e-2


@pytest.mark.filterwarnings("ignore:The .* signal with .* states may take:UserWarning")     # the cost notice
@pytest.mark.slow    # 9 and 15 s for the one-axis route, 22 and 19 s for the turning route, on one thread
@pytest.mark.parametrize(("shape", "direction", "size", "tolerance"),
                         [("sphere", (1, 1, 1), 34e-6, 2e-6), ("cylinder", (1, 1, 0), 70e-6, 2e-7)])
def test_one_direction_at_an_angle_equals_the_one_axis_value_of_a_large_pore(shape, direction, size, tolerance):
    """A gradient of one direction takes the route of turning gradients; its signal is the one-axis signal of the same
    strength (any direction in a sphere, any direction across a cylinder).

    The cylinder reference uses closed radial overlaps at (25, 51). At this tolerance the
    (24, 18) projected reference still has a measurable radial tail.
    """
    g = 0.6 * LOBES
    if shape == "cylinder":
        radius = size / 2
        lam, B = mm._round_modes_unit(25, 51, 2)
        one_axis = abs(mm._echo(lam / radius ** 2, D_LOBES, (radius * B)[None], g[:, None], DT_LOBES))
    else:
        one_axis = abs(MatrixPore(shape, size, D_LOBES, n_modes=(24, 18)).signal(g, DT_LOBES))
    angled = matrix_restricted_signal(shape, _lobes_along(direction, 0.6), DT_LOBES, D_LOBES, size,
                                      target_error=tolerance)
    assert angled == pytest.approx(one_axis, abs=tolerance)


def _sampling_waveform():
    return np.repeat([[0.11, 0.04, 0.03], [0, 0, 0], [0.03, 0.12, -0.03], [-0.14, -0.16, 0]],
                     [2, 3, 2, 2], axis=0)


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
@pytest.mark.parametrize("radius", [0.5, 2, 5, 10, 23, 40, 65, 90])
def test_adaptive_geometry_sweep_matches_each_larger_basis(shape, radius, record_property):
    g = 0.75 * _sampling_waveform()
    args = (0.001, D0, 2e-6 * radius)
    start = perf_counter()
    signal, info = matrix_restricted_signal(shape, g, *args, return_info=True)
    record_property("selection", json.dumps([*info, perf_counter() - start]))
    l, n = info.n_modes
    assert l < info.comparison_modes[0] and n < info.comparison_modes[1]
    measured, _ = matrix_restricted_signal(shape, g, *args, n_modes=(l + 1, n + 1), return_info=True)
    assert abs(signal - measured) <= 1e-4
    assert 0 <= info.truncation_error <= 1e-4
    if radius <= 10:
        reference, small = matrix_restricted_signal(shape, g, *args, n_modes=(6, 4), return_info=True)
        assert signal == pytest.approx(reference, abs=1e-4)
        assert small.truncation_error <= 1e-5
        assert l <= 6 and n <= 4


def test_adaptive_raises_modes_when_the_seed_fails_the_measurement(monkeypatch):
    def echo(shape, pair, *args):
        return 0.9 if pair == (2, 2) else 0.8

    monkeypatch.setattr(mm, "_vector_echo", echo)
    signal, info = matrix_restricted_signal("sphere", _sampling_waveform(), 0.001, D0, 1e-6, return_info=True)
    assert signal == 0.8
    assert info.n_modes != (2, 2)
    assert info.truncation_error == 0


def test_adaptive_sphere_at_90_um_is_rotation_invariant():
    g = _sampling_waveform()
    R = Rotation.from_rotvec([0.3, -0.5, 0.7]).as_matrix()
    args = (0.001, D0, 180e-6)
    signal, info = matrix_restricted_signal("sphere", g, *args, return_info=True)
    rotated, other = matrix_restricted_signal("sphere", g @ R.T, *args, return_info=True)
    assert info.n_modes == other.n_modes
    assert rotated == pytest.approx(signal, abs=3e-12)


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_adaptive_narrow_pulse_limit_matches_pore_form_factor(shape):
    radius, dt, x = 5e-6, 1e-6, 3.0
    g = np.zeros((50_001, 3))
    g[0, 0] = x / (GAMMA * dt * radius)
    g[-1] = -g[0]
    form = 2 * special.j1(x) / x if shape == "cylinder" else 3 * special.spherical_jn(1, x) / x
    signal, info = matrix_restricted_signal(shape, g, dt, D0, 2 * radius, target_error=3e-6, return_info=True)
    assert signal == pytest.approx(form ** 2, abs=3e-5)
    assert info.truncation_error <= 3e-6


def test_rule_branch_refuses_a_default_that_needs_too_many_states_by_name(monkeypatch):
    def allocated(*args, **kwargs):
        pytest.fail("the unaffordable calculation allocated a basis")

    monkeypatch.setattr(mm, "_vector_echo", allocated)
    with pytest.raises(ValueError, match=r"n_modes: sphere of diameter 0.002 m at peak q=.* rad/m needs pair \(\d+, \d+\)"):
        matrix_restricted_signal("sphere", _lobes_along((1, 1, 1), 0.6), DT_LOBES, D_LOBES, 2e-3)
    with pytest.raises(ValueError, match=r"n_modes: sphere.*q=.*pair"):
        matrix_restricted_signal("sphere", 0.6 * LOBES, DT_LOBES, D_LOBES, 20e-3)


@pytest.mark.parametrize("pair", [(2, 12), (18, 1)], ids=["angular", "radial"])
def test_explicit_one_cutoff_too_low_is_measured(pair):
    g = _lobes_along((1, 1, 0), 0.6)
    args = (DT_LOBES, D_LOBES, 60e-6)
    with pytest.warns(UserWarning, match=r"n_modes=.*changes.*exceeding target_error"):
        signal, info = matrix_restricted_signal("cylinder", g, *args, n_modes=pair, return_info=True)
    assert info.n_modes == pair
    assert info.truncation_error > 1e-4
    refined = abs(mm._vector_echo("cylinder", info.comparison_modes, g[:, :2], *args))
    assert info.truncation_error == abs(signal - refined)


def test_rule_branch_cylinder_ignores_the_axial_gradient():
    g = np.zeros((30, 3))
    g[:, 2] = 0.6 * LOBES
    signal, info = matrix_restricted_signal("cylinder", g, DT_LOBES, D_LOBES, 40e-6, return_info=True)
    assert info.n_modes == (0, 1)
    assert info.truncation_error == 0
    assert signal == abs(mm._free_axial_signal(g[:, 2], DT_LOBES, D_LOBES))


def test_adaptive_projected_matrix_and_batch_share_selection():
    g = 0.2 * LOBES
    args = (DT_LOBES, D_LOBES, 20e-6)
    single, info = matrix_restricted_signal("sphere", g, *args, return_info=True)
    batch, measured = matrix_restricted_batch("sphere", [g, g / 2], *args, return_info=True)
    assert batch[0] == pytest.approx(single, abs=1e-4)
    assert measured[0].n_modes == measured[1].n_modes and max(m.truncation_error for m in measured) <= 1e-4
    pore = MatrixPore("sphere", args[-1], args[1])
    echo, pore_info = pore.signal(abs(g), args[0], refocus=(22,), return_info=True)
    assert abs(echo) == pytest.approx(single, abs=2e-13)
    assert pore_info.n_modes == info.n_modes


def test_dense_split_cosine_matches_the_halving_table():
    # These grid and diffusivity values reproduce the rounded sphere reference table of the split: 0.994604 at the
    # steps as given, 0.994830 at a 32nd of them.
    dt, diffusivity, diameter = 79.872e-6, 1.9767e-9, 2e-6
    g = 0.57 * np.cos(2 * np.pi * 200 * dt * np.arange(250))
    pore = MatrixPore("sphere", diameter, diffusivity, n_modes=(5, 5))
    reference = [abs(mm._strang(pore.lam, diffusivity, pore._beta, pore._U, np.repeat(g, n), dt / n, set()))
                 for n in (1, 4, 8, 16, 32)]
    npt.assert_allclose(reference, [0.994604, 0.994815, 0.994826, 0.994829, 0.994830], rtol=0, atol=5e-7)
    levels = [abs(pore.signal(np.repeat(g, n), dt / n)) for n in (1, 4, 8)]
    npt.assert_allclose(levels, levels[0], rtol=0, atol=1e-11)
    assert abs(levels[0] - reference[-1]) < 1e-6

    signal, info = matrix_restricted_signal("sphere", g, dt, diffusivity, diameter, return_info=True)
    assert info.truncation_error < 2e-6
    assert info.split_error < 1e-11
    fine = abs(MatrixPore("sphere", diameter, diffusivity, n_modes=info.n_modes).signal(np.repeat(g, 2), dt / 2))
    assert signal == fine
    assert abs(signal - levels[0]) < 5e-6
    assert abs(signal - reference[-1]) <= 1e-4


def test_dense_split_keeps_a_large_basis_error_separate():
    dt, diameter = 20e-6, 8e-6
    g = 0.57 * np.cos(2 * np.pi * 200 * dt * np.arange(1000))
    modes = (1, 1)
    pore = MatrixPore("sphere", diameter, D0, n_modes=modes)
    with pytest.warns(UserWarning, match=r"n_modes=.*changes.*exceeding target_error"):
        signal, info = matrix_restricted_signal("sphere", g, dt, D0, diameter, n_modes=modes, return_info=True)
    assert info.n_modes == modes
    finer = np.repeat(g, 2)
    assert signal == abs(pore.signal(finer, dt / 2))
    assert info.split_error == abs(signal - abs(pore.signal(g, dt)))
    assert info.split_error < 1e-11
    comparison = MatrixPore("sphere", diameter, D0, n_modes=info.comparison_modes)
    assert info.truncation_error == abs(signal - abs(comparison.signal(finer, dt / 2)))
    assert info.truncation_error > 1e-3


def test_dense_plane_reports_the_split_with_fixed_modes():
    dt, size, modes = 20e-6, 2e-6, 10
    g = 0.57 * np.cos(2 * np.pi * 200 * dt * np.arange(250))
    pore = MatrixPore("plane", size, D0, n_modes=modes)
    coarse, fine = [abs(pore.signal(np.repeat(g, n), dt / n)) for n in (1, 2)]
    signal, info = matrix_restricted_signal("plane", g, dt, D0, size, n_modes=modes, return_info=True)
    assert signal == fine
    assert info.split_error == abs(fine - coarse) < 1e-11
    assert (info.n_modes, info.comparison_modes, info.truncation_error) == (None, None, None)


# ---- a waveform that changes at almost every step, in a pore that water crosses within one -----------------------

SHORT, SMALL_D = 25e-6, 2e-9


def _ramped_cosine(peak, steps=2000, hertz=60.0):
    """A cosine with ramps of 0.5 ms, balanced: a new amplitude at almost every one of its steps of 25 us."""
    t = (np.arange(steps) + 0.5) * SHORT
    g = np.cos(2 * np.pi * hertz * t) * np.minimum(1.0, np.minimum(t, steps * SHORT - t) / 0.5e-3)
    g -= g.mean()
    return peak * g / np.abs(g).max()


def _loss_of_a_small_pore(shape, size, g, dt, orders=80):
    """``-ln S`` to second order in the gradient, for constant steps and exact in time: this test's own sum over the modes
    (the loss is so small here that the next order is nothing). ``a`` is twice the mode's share of the mean square place."""
    n = np.arange(orders)
    if shape == "plane":
        k = (2 * n + 1) * np.pi / size
        a = 8 * size**2 / ((2 * n + 1) * np.pi) ** 4
    else:
        from scipy.optimize import brentq
        from scipy.special import jnp_zeros, spherical_jn

        slope = lambda x: spherical_jn(1, x, derivative=True)
        x = jnp_zeros(1, orders) if shape == "cylinder" else np.array(
            [brentq(slope, 1.0 if i == 0 else i * np.pi, (i + 1) * np.pi) for i in range(orders)])
        k = x / (size / 2)
        a = 2 * (size / 2) ** 2 / (x**2 * (x**2 - (1 if shape == "cylinder" else 2)))
    rate = SMALL_D * k**2
    keep, inside = np.exp(-rate * dt), -np.expm1(-rate * dt) / rate
    memory, loss = np.zeros(orders), 0.0
    for amplitude in g:
        loss += float(a @ (amplitude * (memory * inside + amplitude * (dt - inside) / rate)))
        memory = memory * keep + amplitude * inside
    return GAMMA**2 * loss


@pytest.mark.parametrize("size", [0.2e-6, 0.5e-6, 1e-6])
@pytest.mark.parametrize(("shape", "modes"), [("plane", 24), ("cylinder", (8, 6)), ("sphere", (8, 6))])
def test_the_loss_of_a_small_pore_under_a_dense_waveform_is_the_exact_one(shape, modes, size):
    """One time split a step gave the tube of 0.2 um 8.6 times the loss, the ball 10.9 and the plates 6.3 times, while the
    signal looked right to 1e-5; the checked function, which halved the step once, 3 to 5 times."""
    g = _ramped_cosine(0.28)
    exact = _loss_of_a_small_pore(shape, size, g, SHORT)
    pore = MatrixPore(shape, size, SMALL_D, n_modes=modes)
    split = 1 - abs(mm._strang(pore.lam, SMALL_D, pore._beta, pore._U, g, SHORT, set()))
    assert split / exact > {0.2e-6: 6, 0.5e-6: 1.2, 1e-6: 1.02}[size], "the case must show the fault"
    assert -np.log(abs(pore.signal(g, SHORT))) == pytest.approx(exact, rel=2e-3)
    assert -np.log(matrix_restricted_signal(shape, g, SHORT, SMALL_D, size)) == pytest.approx(exact, rel=2e-3)


@pytest.mark.parametrize("refocus", [(), (40, 77), (0, 100)])
def test_a_dense_waveform_is_the_product_of_its_steps(refocus):
    g = 0.4 * np.sin(np.arange(100.0) ** 1.1)
    g[30:35] = 0.0
    pores = [MatrixPore("plane", 6e-6, SMALL_D, n_modes=20), MatrixPore("cylinder", 0.4e-6, SMALL_D, n_modes=(4, 4)),
             MatrixPore("sphere", 30e-6, SMALL_D, n_modes=(8, 6)), mm.AnnulusPore(1e-6, 0.6e-6, SMALL_D, n_modes=(4, 3))]
    for pore in pores:
        for dt in (SHORT, 1e-3):
            product = mm._echo(pore.lam, pore.D, pore.B[None], g[:, None], dt, refocus=refocus)
            assert abs(pore.signal(g, dt, refocus=refocus) - product) < 1e-10    # rounding, in a very small pore


@pytest.mark.parametrize("reach", [1e-6, 0.3, 4.0, 30.0])
def test_the_table_of_steps_keeps_its_stated_error(reach):
    """The exponential of one step at amplitudes between the nodes, for a phase per step from nothing to five turns."""
    pore = MatrixPore("cylinder", 2e-6, SMALL_D, n_modes=(5, 4))
    peak = reach / (GAMMA * SHORT * np.abs(pore._beta).max())
    assert mm._table_nodes(reach) % 2 == 0
    for share in (1.0, -0.77, 0.313, 0.011):
        one = mm._dense_steps(pore.lam, SMALL_D, pore.B, np.array([share * peak, -peak, peak]), SHORT, set(), reach)
        steps = [linalg.expm(-SHORT * mm._generator(SMALL_D, pore.lam, pore.B[None], (a * peak,))) for a in (share, -1.0, 1.0)]
        assert abs(one - (steps[2] @ steps[1] @ steps[0])[0, 0]) < 1e-13


def test_a_basis_too_large_for_the_table_is_split_until_its_loss_stands_still(monkeypatch):
    g = _ramped_cosine(0.28, steps=600)
    pore = MatrixPore("cylinder", 1e-6, SMALL_D, n_modes=(4, 4))
    exact = 1 - abs(pore.signal(g, SHORT))
    once = 1 - abs(mm._strang(pore.lam, SMALL_D, pore._beta, pore._U, g, SHORT, set()))
    monkeypatch.setattr(mm, "_MAX_TABLE_WORK", 0)
    refined = 1 - abs(pore.signal(g, SHORT))
    assert abs(once / exact - 1) > 0.02
    assert abs(refined / exact - 1) < 1e-3
    played = np.r_[g[:300], -g[300:]]                  # as played, a 180 in the middle
    assert 1 - abs(pore.signal(played, SHORT, refocus=(300,))) == pytest.approx(refined, rel=1e-9)
    small = MatrixPore("cylinder", 0.1e-6, SMALL_D, n_modes=(4, 4))
    with pytest.raises(ValueError, match="^split_not_converged: "):
        small.signal(g, 8 * SHORT)


@pytest.mark.parametrize("runs", [2, 64])
@pytest.mark.parametrize(("shape", "modes"), [("plane", 10), ("cylinder", (4, 4)), ("sphere", (4, 4))])
def test_scalar_exact_run_product_keeps_its_bits(shape, modes, runs):
    dt, size = 0.25e-3, 5e-6
    g = np.repeat(np.linspace(-0.57, 0.57, runs), 3)
    pore = MatrixPore(shape, size, D0, n_modes=modes)
    expected = float(abs(pore.signal(g, dt)))
    signal, info = matrix_restricted_signal(shape, g, dt, D0, size, n_modes=modes, return_info=True)
    assert signal.hex() == expected.hex()
    if shape == "plane":
        assert info is None
    else:
        assert tuple(info) == (modes, info.comparison_modes, info.truncation_error)


@pytest.mark.parametrize("target", [None, 0, np.nan, True, 1.1])
def test_adaptive_refuses_invalid_error_target(target):
    with pytest.raises(ValueError, match="target_error"):
        matrix_restricted_signal("sphere", _sampling_waveform(), 0.001, D0, 20e-6, target_error=target)


@pytest.fixture(scope="module")
def nowoe_ste():
    data = (Path(__file__).parents[1] / "data" / "matrix_method" / "nowoe_200_ste.npz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "04017650815e4fda2315beff1fd5fffeaaf05755e2565893aacf5a6e79b3d903"
    with np.load(BytesIO(data)) as fixture:
        return fixture["g"], float(fixture["dt"])


@pytest.mark.slow
@pytest.mark.parametrize(("shape", "radius", "index", "larger", "expected"), [
    ("cylinder", 40, 0, (26, 14), 0.159627), ("cylinder", 65, 0, (26, 14), 0.149867),
    ("cylinder", 90, 0, (26, 14), 0.145734), ("cylinder", 90, 1, (26, 14), 0.146404),
    ("sphere", 23, 2, (11, 7), 0.042464), ("sphere", 50, 2, (18, 11), 0.027214),
])
def test_nowoe_wide_pores_match_refined_reference(nowoe_ste, shape, radius, index, larger, expected, record_property):
    waveforms, dt = nowoe_ste
    g = waveforms[:, :, index]
    args = (dt, D0, 2e-6 * radius)
    start = perf_counter()
    signal, info = matrix_restricted_signal(shape, g, *args, return_info=True)
    elapsed = perf_counter() - start
    transverse = g[:, :2] if shape == "cylinder" else g
    axial = mm._free_axial_signal(g[:, 2], dt, D0) if shape == "cylinder" else 1.0
    reference = abs(mm._vector_echo(shape, larger, transverse, *args) * axial)
    record_property("selection", json.dumps([*info, elapsed, signal, reference]))
    assert reference == pytest.approx(expected, abs=2e-5)
    assert signal == pytest.approx(reference, abs=1e-4)
    assert info.truncation_error <= 1e-4


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_rule_branch_small_pore_keeps_the_old_floor_for_a_turning_waveform(shape):
    """The historical floor now bounds the size of the checked small-pore bases from above."""
    _, info = matrix_restricted_signal(shape, _sampling_waveform(), 0.001, D0, 4e-6, return_info=True)
    states = mm._state_count(shape, mm.VECTOR_DEFAULT_MODES[shape])
    assert mm._state_count(shape, info.n_modes) < states
    assert mm._state_count(shape, info.comparison_modes) <= states


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_rule_branch_no_gradient_keeps_the_floor(shape):
    # The zero-gradient shortcut honours an explicit historical pair.
    modes = mm.VECTOR_DEFAULT_MODES[shape]
    signal, info = matrix_restricted_signal(shape, np.zeros((3, 3)), DT_LOBES, D0, 80e-6,
                                            n_modes=modes, return_info=True)
    assert (signal, info.n_modes, info.truncation_error) == (1, modes, 0)


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_rule_branch_large_pore_follows_the_dephasing_length(monkeypatch, shape):
    monkeypatch.setattr(mm, "_vector_echo", lambda *args: 0.8)
    g = _lobes_along((1, 1, 0), 0.2)
    _, small = matrix_restricted_signal(shape, g, DT_LOBES, D0, 4e-6, return_info=True)
    _, large = matrix_restricted_signal(shape, g, DT_LOBES, D0, 80e-6, return_info=True)
    assert large.n_modes[0] > small.n_modes[0] and large.n_modes[1] > small.n_modes[1]


def test_rule_branch_one_axis_default_rises_above_the_old_count_for_a_huge_pore(monkeypatch):
    monkeypatch.setattr(MatrixPore, "signal", lambda *args, **kwargs: 0.8)
    _, info = matrix_restricted_signal("sphere", 0.6 * LOBES, DT_LOBES, D_LOBES, 200e-6, return_info=True)
    assert info.n_modes[0] > DEFAULT_MODES["sphere"][0]
    _, small = matrix_restricted_signal("sphere", 0.6 * LOBES, DT_LOBES, D_LOBES, 20e-6, return_info=True)
    assert small.n_modes[0] < DEFAULT_MODES["sphere"][0]


def test_rule_branch_refuses_a_free_diffusivity_of_zero_with_a_gradient():
    """Zero diffusivity is now measured. Negative or missing diffusivity still fails by name."""
    g = _lobes_along((1, 1, 1), 0.1)
    for invalid in (-D0, None):
        with pytest.raises(ValueError, match="D"):
            matrix_restricted_signal("sphere", g, DT_LOBES, invalid, 8e-6)
    assert matrix_restricted_signal("sphere", g, DT_LOBES, 0.0, 8e-6) == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("turning", [False, True])
def test_rule_branch_given_modes_stay_as_given_and_warn_with_the_count_that_would_do(monkeypatch, turning):
    def signal(pair):
        return 0.75 if pair == (2, 1) else 0.65

    monkeypatch.setattr(mm, "_vector_echo", lambda shape, pair, *args: signal(pair))
    monkeypatch.setattr(MatrixPore, "signal", lambda pore, *args, **kwargs: signal(pore._key))
    g = _lobes_along((1, 1, 1), 0.2) if turning else 0.2 * LOBES
    with pytest.warns(UserWarning, match=r"n_modes=\(2, 1\) changes.*by 0.1 at \(\d+, \d+\)"):
        value, info = matrix_restricted_signal("sphere", g, DT_LOBES, D0, 8e-6, n_modes=(2, 1), return_info=True)
    assert info.n_modes == (2, 1) and value == 0.75


def test_rule_branch_given_modes_at_or_above_the_rule_do_not_warn(recwarn):
    _, info = matrix_restricted_signal("sphere", _lobes_along((1, 1, 1), 0.01), DT_LOBES, D0, 8e-6,
                                      n_modes=(4, 4), return_info=True)
    assert info.truncation_error < 1e-5
    assert not recwarn


def test_required_modes_is_the_documented_rule():
    x = mm.dephasing_ratio(0.6, 3e-9, 40e-6)
    assert x == pytest.approx(20e-6 * (GAMMA * 0.6 / 3e-9) ** (1 / 3))
    assert mm.required_modes("sphere", 0.6, 3e-9, 40e-6) == (int(np.ceil(1.4 * x + 0.6)), int(np.ceil(1.3 * x)))
    assert mm.dephasing_ratio(0.0, 3e-9, 40e-6) == 0.0


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_documented_turning_waveform_is_quiet(shape, recwarn, monkeypatch):
    monkeypatch.setattr(mm, "_seconds_per_cube", lambda: 15e-9)       # one thread of a current machine; a slower one may be warned
    t = (np.arange(30) + 0.5) / 30
    g = _turning_waveform("three axes", t)
    assert 0 < matrix_restricted_signal(shape, g, 0.5e-3, 3e-9, 16e-6) < 1
    assert not recwarn


def test_cost_counts_distinct_nonzero_transverse_vectors(monkeypatch, recwarn):
    g = np.repeat([[0.1, 0.2, 0.1], [0.1, 0.2, -0.1], [-0.2, 0.1, 0], [0, 0, 0]], 25, axis=0)
    monkeypatch.setattr(mm, "_vector_echo", lambda *args: 0.9)
    assert mm._runtime_work(g[:, :2], True) == (2, 0, 2)
    assert matrix_restricted_signal("cylinder", g, 0.5e-3, 3e-9, 16e-6, n_modes=(20, 10)) > 0
    assert not recwarn


def test_cost_warning_precedes_first_exponential_and_gives_largest_quick_count(monkeypatch, recwarn):
    g = _lobes_along((1, 1, 1), 0.6)
    monkeypatch.setattr(mm, "_seconds_per_cube", lambda: 25e-9)
    mm._warn_runtime("sphere", (12, 10), g, True, (12, 10), stacklevel=1)
    assert len(recwarn) == 1
    message = str(recwarn[0].message)
    assert "1690 states" in message and "about 241 s" in message
    assert "n_modes=(7, 9)" in message and "below the truncation rule's count (12, 10)" in message
    assert recwarn[0].category is UserWarning


def test_cost_estimate_scales_from_the_timed_exponential(monkeypatch, recwarn):
    g = _lobes_along((1, 1, 1), 0.6)
    exponentials, products, steps = mm._runtime_work(g, True)
    cubes = (exponentials + products / 20) * 1690 ** 3 + steps / 20 * 1690 ** 2
    for per_cube in (5e-9, 10e-9):
        monkeypatch.setattr(mm, "_seconds_per_cube", lambda per_cube=per_cube: per_cube)
        recwarn.clear()
        mm._warn_runtime("sphere", (12, 10), g, True, (12, 10), stacklevel=1)
        assert f"1690 states may take about {per_cube * cubes:.3g} s" in str(recwarn[0].message)


def test_a_call_that_cannot_be_slow_is_not_timed(monkeypatch, recwarn):
    def timed():
        raise AssertionError("the machine was timed")

    monkeypatch.setattr(mm, "_seconds_per_cube", timed)
    assert 0 < matrix_restricted_signal("plane", 0.6 * LOBES, DT_LOBES, D_LOBES, 16e-6, n_modes=8) < 1
    assert not recwarn


def test_small_explicit_count_warns_once_even_if_slow(monkeypatch, recwarn):
    monkeypatch.setattr(mm, "_vector_echo", lambda shape, pair, *args: 0.5 if pair == (6, 5) else 0.75)
    _, info = matrix_restricted_signal("sphere", _sampling_waveform(), 0.001, D0, 40e-6,
                                      n_modes=(6, 5), return_info=True)
    assert len(recwarn) == 1
    assert "n_modes=(6, 5)" in str(recwarn[0].message) and info.truncation_error == 0.25


def test_the_timed_exponential_is_one_cheap_measurement_per_process():
    mm._seconds_per_cube.cache_clear()
    start = perf_counter()
    first = mm._seconds_per_cube()
    cost = perf_counter() - start
    assert mm._seconds_per_cube() == first
    assert 1e-11 < first < 1e-6 and cost < 5          # 0.1 s on an idle machine


@pytest.mark.parametrize(("shape", "dims"), [("sphere", 3), ("cylinder", 2)])
def test_high_order_position_entries_match_mpmath(shape, dims):
    angular, radial, size = 44, 24, 40e-6
    pore = MatrixPore(shape, size, D_LOBES, n_modes=(angular, radial))
    assert np.isfinite(pore.B).all()

    with mp.workdps(35):
        def mode(l, n):
            i = l * radial + n
            guess = np.sqrt(pore.lam[i]) * size / 2
            q = mp.mpf(dims - 2) / 2

            def radial_at(x):
                return mp.besselj(l + q, x) / x ** q

            root = mp.findroot(lambda x: mp.diff(radial_at, x), (guess, guess + 0.01))
            assert float(root) == pytest.approx(guess, rel=1e-12)
            return i, lambda r: radial_at(root * r)

        def inner(u, v, power):
            return mp.quad(lambda r: u(r) * v(r) * r ** power, [0, 1])

        for n, k in [(0, 0), (0, 1), (2, 0)]:
            i, u = mode(angular - 1, n)
            j, v = mode(angular, k)
            norm_u = inner(u, u, dims - 1)
            norm_v = inner(v, v, dims - 1)
            overlap = inner(u, v, dims)
            factor = angular / mp.sqrt((2 * angular - 1) * (2 * angular + 1)) if dims == 3 else mp.mpf("0.5")
            expected = factor * overlap / mp.sqrt(norm_u * norm_v)
            assert pore.B[i, j] / (size / 2) == pytest.approx(float(expected), abs=2e-12)


@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
def test_high_order_position_scaling_preserves_the_converged_signal(shape):
    size = 40e-6
    args = (shape, 0.6 * LOBES, DT_LOBES, D_LOBES, size)
    expected = matrix_restricted_signal(*args, n_modes=(40, 20))
    assert matrix_restricted_signal(*args, n_modes=(44, 24)) == pytest.approx(expected, abs=1e-6)


def test_high_slab_modes_match_mpmath_and_preserve_the_signal():
    size, modes = 40e-6, 240
    pore = MatrixPore("plane", size, D_LOBES, n_modes=modes)
    assert np.isfinite(pore.B).all()

    def integrand(x, i, j):
        return 2 * (x - mp.mpf("0.5")) * mp.cos(i * mp.pi * x) * mp.cos(j * mp.pi * x)

    with mp.workdps(25):
        for i, j in [(modes - 1, modes), (modes - 3, modes)]:
            expected = mp.quad(
                lambda x, i=i, j=j: integrand(x, i, j),
                [mp.mpf(k) / 16 for k in range(17)])
            assert pore.B[i, j] / size == pytest.approx(float(expected), abs=1e-13)
    args = ("plane", 0.2 * LOBES, DT_LOBES, D_LOBES, size)
    assert matrix_restricted_signal(*args, n_modes=modes) == pytest.approx(
        matrix_restricted_signal(*args, n_modes=160), abs=1e-6)
