"""Water in a harmonic potential (``dmipy_analytic.confined``): the free-diffusion limit and the smooth approach to it,
the refusal of an unbalanced waveform along a free axis, the one-mode step shared with the cylinder and the sphere (against quadrature and against itself on finer steps), the
closed forms of two and four rectangular pulses against the waveform on any steps, the
direction average (series against quadrature, each with its stated error; three different rates against an
independent Monte Carlo over rotations) and the four numbers quoted for the figure of the 2021 article."""
from math import factorial

import numpy as np
import pytest

from dmipy_analytic import confined
from dmipy_analytic._gaussian_phase import memory_moments, mode_integral
from dmipy_analytic.constants import GAMMA

D = 2e-9
G0, DELTA, BIG_DELTA, TM = 0.05, 0.01, 0.03, 0.02


def _pair_waveform(n_per, n1, n2=None, tm=TM):
    """Sampled pulses on sample edges: pair 1 (+, -) along ``n1``; pair 2 (-, +) along ``n2`` from ``BIG_DELTA + tm``."""
    dt = DELTA / n_per
    k = int(round(BIG_DELTA / dt))
    total = 2 * k + int(round(tm / dt)) + n_per if n2 is not None else k + n_per
    g = np.zeros((total, 3))
    g[:n_per] += G0 * np.asarray(n1)
    g[k:k + n_per] -= G0 * np.asarray(n1)
    if n2 is not None:
        s = k + int(round(tm / dt))
        g[s:s + n_per] -= G0 * np.asarray(n2)
        g[s + k:s + k + n_per] += G0 * np.asarray(n2)
    return g, dt


def _balanced_random(n_t=300, seed=3):
    g = np.random.default_rng(seed).normal(size=(n_t, 3)) * 0.02
    return g - g.mean(axis=0)


# -------------------------------------------------------------------------------------------- free diffusion, small rates

def test_a_rate_of_zero_is_free_diffusion_with_b_d():
    g, dt = _pair_waveform(400, [0, 0, 1])
    b = GAMMA ** 2 * G0 ** 2 * DELTA ** 2 * (BIG_DELTA - DELTA / 3)
    s = confined.signal(g, dt, D, [7.0, 40.0, 0.0])         # the pair is along z, the free axis
    assert s == pytest.approx(np.exp(-b * D), rel=2e-6)
    assert confined.pgse_signal(G0, DELTA, BIG_DELTA, D, [7.0, 40.0, 0.0], [0, 0, 1]) == pytest.approx(
        np.exp(-b * D), rel=1e-13)
    assert confined.t_self(DELTA, BIG_DELTA, D, 0.0) == pytest.approx(2 * D * DELTA ** 2 * (BIG_DELTA - DELTA / 3),
                                                                       rel=1e-13)


def test_rates_of_0_1e12_1e6_and_1_run_smoothly_into_each_other():
    g = _balanced_random()
    dt = 1e-4
    values = {w: confined.signal(g, dt, D, [3.0, 5.0, w]) for w in (0.0, 1e-12, 1e-6, 1.0)}
    assert values[0.0] == pytest.approx(values[1e-12], rel=0, abs=1e-13)
    # the rate enters at first order: (D / Omega) e^{-Omega s} = D / Omega - D s + D Omega s^2 / 2 - ...
    slope = (confined.signal(g, dt, D, [3.0, 5.0, 1e-3]) - values[0.0]) / 1e-3
    assert values[1e-6] - values[0.0] == pytest.approx(slope * 1e-6, rel=2e-3)
    assert values[1.0] - values[0.0] == pytest.approx(slope * 1.0, rel=0.1)         # rate 1 is a small step as well
    # a pair of pulses in closed form, where the rates differ by twelve orders of magnitude
    t = [confined.t_self(DELTA, BIG_DELTA, D, w) for w in (0.0, 1e-12, 1e-6, 1.0)]
    assert t[1] == pytest.approx(t[0], rel=1e-12) and t[2] == pytest.approx(t[0], rel=1e-5)
    assert t[3] == pytest.approx(t[0], rel=1e-3)
    x = [confined.t_cross(DELTA, BIG_DELTA, TM, D, w) for w in (0.0, 1e-12, 1e-6)]
    assert max(abs(v) for v in x) < 1e-20                  # zero to rounding (the terms are ~1e-10)


def test_the_closed_form_passes_through_its_two_branches_without_a_step():
    below, above = confined._psi2(1.0 - 1e-12, 1.0), confined._psi2(1.0 + 1e-12, 1.0)
    assert above == pytest.approx(below, rel=1e-11)
    x = np.array([0.5, 1.5, 3.0])
    exact = np.array([sum((-xi) ** k / factorial(k + 3) for k in range(60)) for xi in x])
    assert confined._psi2(x, 1.0) / x ** 3 == pytest.approx(exact, rel=1e-13)


def test_an_unbalanced_waveform_along_a_free_axis_is_refused_by_name():
    g = np.zeros((50, 3))
    g[:10, 2] = 0.05
    with pytest.raises(confined.UnbalancedWaveformError, match="net moment"):
        confined.signal(g, 1e-4, D, [1.0, 1.0, 0.0])
    with pytest.raises(confined.UnbalancedWaveformError):
        confined.phase_tensors(g, 1e-4, D, [1.0, 1.0, 0.0])
    # the same waveform along an axis with a rate (even 1e-12) is a finite signal; free along another axis is fine
    assert 0.0 <= confined.signal(g, 1e-4, D, [0.0, 0.0, 1e-12]) <= 1.0
    assert 0.0 < confined.signal(g, 1e-4, D, [0.0, 0.0, 5.0]) < 1.0


@pytest.mark.parametrize("omega", [[1, 1], [-1.0, 1.0, 1.0], [np.nan, 1.0, 1.0]])
def test_bad_rates_are_refused(omega):
    with pytest.raises(ValueError):
        confined.signal(np.zeros((4, 3)), 1e-3, D, omega)


def test_bad_waveforms_are_refused():
    for g, dt in ((np.zeros((4, 2)), 1e-3), (np.full((4, 3), np.nan), 1e-3), (np.zeros((4, 3)), 0.0)):
        with pytest.raises(ValueError):
            confined.signal(g, dt, D, [1.0, 1.0, 1.0])


# ------------------------------------------------------------------------------------------------------ the one step

def _by_quadrature(G, dt, kernel):
    """``int int G(t) G(t') kernel(|t - t'|)`` of a waveform held over its steps, step by step with Gauss points: a step with
    itself is cut along ``t = t'``, where the kernel has its corner."""
    x, w = np.polynomial.legendre.leggauss(80)
    x, w = 0.5 * dt * (x + 1), 0.5 * dt * w
    total = 0.0
    for i, g in enumerate(G):
        total += g * g * 2 * sum(wa * a / dt * np.sum(w * kernel(a - x * a / dt)) for a, wa in zip(x, w))
        for j in range(i):
            total += 2 * g * G[j] * np.sum(np.outer(w, w) * kernel((i - j) * dt + x[:, None] - x[None, :]))
    return total


@pytest.mark.parametrize("decays_in_a_step", [1e-3, 0.3, 0.999, 1.001, 4.0, 40.0])
def test_a_step_is_integrated_and_not_sampled(decays_in_a_step):
    G, dt = np.array([1.0, 0.4, -0.7, 0.0, -1.2]), 5e-5
    rate = decays_in_a_step / dt
    assert mode_integral(G, dt, rate) == pytest.approx(_by_quadrature(G, dt, lambda s: np.exp(-rate * s)), rel=1e-12, abs=0)
    _, S = memory_moments(G, dt, rate)
    assert S[0, 0] == pytest.approx(_by_quadrature(G, dt, lambda s: -np.expm1(-rate * s) / rate), rel=1e-12, abs=0)


@pytest.mark.parametrize("rate", [0.0, 1.0, 1e3, 2e4, 5e6])
def test_the_same_waveform_on_finer_steps_gives_the_same_number(rate):
    G, dt = _balanced_random(60)[:, 0] + 0.003, 5e-5
    fine = np.repeat(G, 100)
    (_, S), (_, S_fine) = memory_moments(G, dt, rate), memory_moments(fine, dt / 100, rate)
    assert S_fine[0, 0] == pytest.approx(S[0, 0], rel=1e-11, abs=0)
    if rate:
        assert mode_integral(fine, dt / 100, rate) == pytest.approx(mode_integral(G, dt, rate), rel=1e-11, abs=0)


@pytest.mark.parametrize("rate", [2.0, 150.0, 4e3, 3e5])
def test_the_rearranged_step_is_the_recursion_where_both_are_accurate(rate):
    g = _balanced_random(200)[:, 0] + 0.003                       # not balanced: the recursion is exact here
    dt = 1e-4
    M, S = memory_moments(g, dt, rate)
    split = M[0] ** 2 - rate * S[0, 0]
    assert split == pytest.approx(mode_integral(np.ascontiguousarray(g), dt, rate), rel=1e-9)
    G3 = np.stack([g, 2 * g, -g], axis=1)
    M3, S3 = memory_moments(G3, dt, rate)
    assert S3[0, 1] == pytest.approx(2 * S[0, 0], rel=1e-12, abs=0) and S3[0, 2] == pytest.approx(-S[0, 0], rel=1e-12, abs=0)
    assert np.array_equal(S3, S3.T)


# ------------------------------------------------------------------------------------- closed forms against the steps

@pytest.mark.parametrize("steps", [1, 7, 40])
def test_two_pulses_on_the_steps_give_the_closed_form(steps):
    omega = [60.0, 200.0, 0.0]                                 # one axis free: the pair is balanced
    for n in ([1, 0, 0], [0, 0, 1], list(np.array([1.0, 2.0, 2.0]) / 3)):
        closed = confined.pgse_signal(G0, DELTA, BIG_DELTA, D, omega, n)
        assert confined.signal(*_pair_waveform(steps, n), D, omega) == pytest.approx(closed, rel=1e-12)
        assert 1e-4 < closed < 0.999                           # an exponent that is not negligible


@pytest.mark.parametrize("steps", [1, 7, 40])
def test_four_pulses_on_the_steps_give_the_closed_form(steps):
    omega = [60.0, 200.0, 0.0]
    n1 = np.array([1.0, 0.0, 0.0])
    for ang in (0.0, 1.1, np.pi):
        n2 = np.array([np.cos(ang), np.sin(ang), 0.0])
        n1c = np.array([0.6, 0.0, 0.8]) if ang == 1.1 else n1
        closed = confined.dde_signal(G0, DELTA, BIG_DELTA, TM, D, omega, n1c, n2)
        assert confined.signal(*_pair_waveform(steps, n1c, n2), D, omega) == pytest.approx(closed, rel=1e-12)


def test_the_cross_term_changes_the_signal_with_the_mixing_time():
    omega = [60.0, 60.0, 60.0]
    n = np.array([1.0, 0.0, 0.0])
    near = confined.dde_signal(G0, DELTA, BIG_DELTA, DELTA, D, omega, n, n)
    far = confined.dde_signal(G0, DELTA, BIG_DELTA, 10.0, D, omega, n, n)        # memory long gone: the pairs are independent
    pair = confined.pgse_signal(G0, DELTA, BIG_DELTA, D, omega, n)
    assert far == pytest.approx(pair ** 2, rel=1e-8) and abs(near - far) > 1e-3
    with pytest.raises(ValueError, match="overlap"):
        confined.t_cross(DELTA, BIG_DELTA, 0.5 * DELTA, D, 1.0)


# ------------------------------------------------------------------------------------------------ direction average

OMEGA_AX = [200.0, 200.0, 20.0]


def _tensors(ang, omega=OMEGA_AX):
    return confined.dde_tensors(G0, DELTA, BIG_DELTA, TM, D, omega, ang)       # an exponent of order one


@pytest.mark.parametrize("ang", [0.0, 0.7, np.pi / 2, np.pi])
def test_series_and_quadrature_agree_within_their_stated_errors(ang):
    T = _tensors(ang)
    ser = confined.orientation_average(T, "series", tol=1e-12)
    quad = confined.orientation_average(T, "quadrature", tol=1e-12)
    rot = confined._so3_mean(T, 0.5 * GAMMA ** 2, 24)                       # the same average over all rotations
    assert ser.method == "series" and quad.method == "quadrature"
    assert ser.error <= 1e-11 and quad.error <= 1e-11
    assert abs(ser.signal - quad.signal) <= ser.error + quad.error + 1e-15
    assert abs(rot - quad.signal) <= 1e-10
    assert 0.0 < ser.signal < 1.0


def test_the_series_error_is_not_smaller_than_the_miss_at_a_loose_tolerance():
    T = _tensors(0.7)
    reference = confined.orientation_average(T, "quadrature", tol=1e-13).signal
    for tol in (1e-3, 1e-6, 1e-9):
        ser = confined.orientation_average(T, "series", tol=tol)
        assert ser.error <= tol and abs(ser.signal - reference) <= ser.error


def test_three_different_rates_have_the_quadrature_alone_and_it_meets_a_monte_carlo():
    pytest.importorskip("scipy.spatial")
    from scipy.spatial.transform import Rotation
    omega = [300.0, 90.0, 30.0]
    T = confined.dde_tensors(G0, DELTA, BIG_DELTA, TM, D, omega, 0.9)
    with pytest.raises(ValueError, match="axisymmetric"):
        confined.orientation_average(T, "series")
    auto = confined.orientation_average(T)
    assert auto.method == "quadrature" and auto.error <= 1e-8
    R = Rotation.random(400_000, random_state=1).as_matrix()               # columns: the confinement axes in the lab
    half = 0.5 * GAMMA ** 2
    vals = np.exp(-half * sum(np.einsum("ni,ij,nj->n", R[:, :, a], T[a], R[:, :, a]) for a in range(3)))
    se = vals.std() / np.sqrt(len(vals))
    assert abs(vals.mean() - auto.signal) < 5 * se and se < 5e-4
    assert abs(auto.signal - confined._so3_mean(T, half, 40)) < 1e-9


def test_equal_rates_in_every_axis_give_the_signal_in_any_frame():
    g = _balanced_random(120)
    T = confined.phase_tensors(g, 1e-4, D, [40.0, 40.0, 40.0])
    avg = confined.orientation_average(T)
    assert avg.signal == pytest.approx(confined.signal(g, 1e-4, D, [40.0, 40.0, 40.0]), rel=0, abs=1e-12)
    assert avg.signal < 0.9999


def test_the_waveform_average_agrees_with_the_closed_form_average_of_the_same_pulses():
    ang = 0.9
    n1, n2 = np.array([1.0, 0.0, 0.0]), np.array([np.cos(ang), np.sin(ang), 0.0])
    g, dt = _pair_waveform(160, n1, n2)
    T_sampled = confined.phase_tensors(g, dt, D, OMEGA_AX)
    a = confined.orientation_average(T_sampled, tol=1e-10).signal
    b = confined.dde_average(G0, DELTA, BIG_DELTA, TM, D, OMEGA_AX, ang, tol=1e-10).signal
    assert a == pytest.approx(b, abs=2e-5)


def test_the_average_with_a_free_axis_is_finite_and_the_limit_of_a_small_rate():
    free = confined.dde_average(G0, DELTA, BIG_DELTA, TM, D, [200.0, 200.0, 0.0], 0.5).signal
    small = confined.dde_average(G0, DELTA, BIG_DELTA, TM, D, [200.0, 200.0, 1e-9], 0.5).signal
    assert 0 < free < 1 and free == pytest.approx(small, abs=1e-9)


def test_series_and_quadrature_state_when_they_cannot_reach_the_wanted_error():
    T = _tensors(0.7) * 400.0                                  # a very large exponent: rho beyond the series' reach
    with pytest.raises(confined.NotConvergedError):
        confined.orientation_average(T, "series")
    with pytest.raises(confined.NotConvergedError):
        confined.orientation_average(_tensors(0.7) * 3.0, "quadrature", tol=1e-30, n_max=16)
    with pytest.raises(ValueError):
        confined.orientation_average(np.zeros((3, 3)))


# ------------------------------------------------------------------------------------ the figure's four numbers

def test_my_average_meets_the_four_numbers_quoted_for_the_figure():
    """Rates {1, 1, 0.1}, Delta 10, delta 1 (units of 1/Omega_1), D g^2 / Omega_1^3 = 0.16, mixing times 1 and 30 delta.
    The four numbers (0.427, 0.604, 0.501, 0.507) are those of an independent numerical average at the settings of the
    article's Fig. 3a, not read from the printed figure; the mixing time and the signs are the article's (section II)."""
    om = [1.0, 1.0, 0.1]
    got = {(tm, a): confined.dde_average(0.4, 1.0, 10.0, float(tm), 1.0, om, a, gamma=1.0).signal
           for tm in (1, 30) for a in (0.0, np.pi)}
    assert got[(1, 0.0)] == pytest.approx(0.427, abs=5e-4) and got[(1, np.pi)] == pytest.approx(0.604, abs=5e-4)
    assert got[(30, 0.0)] == pytest.approx(0.501, abs=5e-4) and got[(30, np.pi)] == pytest.approx(0.507, abs=5e-4)


def test_the_closed_forms_are_the_articles_printed_equations():
    """Eqs. 7a and 7b of Yolcu et al. 2021 (arXiv 1912.12760), written out: ``t_self`` is twice the one, ``t_cross`` twice
    the other. Rates and times at which the printed forms keep their digits in float64."""
    rng = np.random.default_rng(4)
    for _ in range(200):
        delta = 10 ** rng.uniform(-3, -2)
        Delta, tm = delta + 10 ** rng.uniform(-3, -1.5, 2)
        D, O = 2e-9, rng.uniform(0.5, 4.0) / delta
        x = np.exp(-O * delta)
        self_ = D / O ** 3 * (-np.expm1(-O * Delta) * (1 - x) ** 2 / x - (1 - x ** 2) / x + 2 * O * delta)
        cross2 = D / O ** 3 * np.exp(-O * (tm - delta)) * (1 - x) ** 2 * np.expm1(-O * Delta) ** 2
        scale = confined.t_self(delta, Delta, D, O)
        assert scale == pytest.approx(2 * self_, rel=1e-11)
        assert confined.t_cross(delta, Delta, tm, D, O) == pytest.approx(cross2, abs=1e-11 * scale)
