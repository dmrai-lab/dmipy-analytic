"""The steady state of diffusion-weighted SSFP for water in a closed pore (``MatrixPore.steady_state``, ``.periods``).

Settings of Tendler et al. 2025 (doi:10.1038/s41598-025-87377-x, Fig. 8): 52 mT/m for 13.56 ms, TR 28 ms, 24 degrees,
D 0.2 um2/ms, T1 600 ms, T2 40 ms, cylinders of 0.5 to 30 um.

The independent road is molecules in a cylinder, walked, turned and relaxed one by one (``_walk``, which shares no
arithmetic with the solver): a Gaussian step with mirror reflection at the wall, ``M+`` wound by
``exp(-i gamma g x dt)`` at the position of the step, the pulse a right-handed rotation about an axis in the
transverse plane (Rodrigues), relaxation per repetition. Every molecule stands at its own place ``x0`` in the voxel,
spread evenly over 200 cycles of the gradient's winding, so the walk holds the winding of the phase over the voxel
without the solver's trick of a mean over ``theta``. Its error stands beside every value: the molecules are in
20 interleaved batches, each evenly spread over ``x0``, and the error is the spread of the batch means.
"""
import warnings
from functools import lru_cache

import numpy as np
import pytest

pytest.importorskip("scipy")

from dmipy_analytic import epg  # noqa: E402
from dmipy_analytic.constants import GAMMA  # noqa: E402
from dmipy_analytic.restricted.matrix_method import MatrixPore, ModeConvergence  # noqa: E402

G, TAU, TR, D, T1, T2, FLIP = 0.052, 13.56e-3, 28e-3, 0.2e-9, 0.6, 0.04, 24.0
DT = 0.452e-3                                   # TAU is 30 steps


def _epg(D_, phase_deg=0.0, flip=FLIP, g=G, tau=TAU, T2_=T2):
    return epg.steady_state(flip, TR, tau, GAMMA * g * tau, D_, T1, T2_, phase_deg=phase_deg).signal


def _walk(radius, D_, g, dt, flip, phase_deg, t1, t2, n_periods, n=30000, seed=7, cycles=200, rest_steps=6,
          batches=20):
    """``M+`` of ``n`` molecules in a cylinder at the end of each of ``n_periods`` repetitions, from the equilibrium,
    as the means of ``batches`` interleaved batches, shape (batches, n_periods): see :func:`_stat`."""
    rng = np.random.default_rng(seed)
    r, a = radius * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    x, y = (r * np.cos(a)).astype(np.float32), (r * np.sin(a)).astype(np.float32)
    area = abs(g.sum() * dt)
    winds = area > 1e-9 * np.abs(g).sum() * dt              # else the waveform has no net area, whatever its rounding
    x0 = (np.arange(n) + 0.5) / n * cycles * 2 * np.pi / (GAMMA * area) if winds else np.zeros(n)
    rest = TR - len(g) * dt
    h = np.concatenate([np.full(len(g), dt), np.full(rest_steps, rest / rest_steps)])
    gk = np.concatenate([g, np.zeros(rest_steps)])
    sigma = np.sqrt(2 * D_ * h)
    f, p = np.deg2rad(flip), np.deg2rad(phase_deg)
    axis = np.array([np.cos(p), np.sin(p), 0.0])
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = np.eye(3) * np.cos(f) + np.sin(f) * cross + (1 - np.cos(f)) * np.outer(axis, axis)
    mp, mz = np.zeros(n, complex), np.ones(n)
    out = np.empty((n_periods, n), complex)
    for k in range(n_periods):
        v = np.stack([mp.real, mp.imag, mz], 1) @ turn.T
        mp, mz = v[:, 0] + 1j * v[:, 1], v[:, 2]
        noise = rng.standard_normal((len(h), 2, n), dtype=np.float32)
        phase = np.zeros(n)
        for s in range(len(h)):
            xn, yn = x + sigma[s] * noise[s, 0], y + sigma[s] * noise[s, 1]
            beyond = np.flatnonzero(xn * xn + yn * yn > radius ** 2)
            if len(beyond):
                rn = np.sqrt(xn[beyond] ** 2 + yn[beyond] ** 2)
                xn[beyond] *= (2 * radius - rn) / rn
                yn[beyond] *= (2 * radius - rn) / rn
            if gk[s] != 0.0:
                phase += (-GAMMA * gk[s] * h[s]) * (x0 + 0.5 * (x + xn))
            x, y = xn, yn
        mp = mp * np.exp(1j * phase) * np.exp(-TR / t2)
        mz = 1 + (mz - 1) * np.exp(-TR / t1)
        out[k] = mp
    return np.stack([out[:, i::batches].mean(1) for i in range(batches)])


def _stat(parts, window=None):
    """``(mean, error_real, error_imag)`` from the batch means ``parts`` (batches, periods): per period, or, with a
    ``window`` of periods, of the mean over that window (taken within each batch). The error is the spread of the
    batch means over the root of their number."""
    b = parts if window is None else parts[:, window].mean(1)
    return b.mean(0), b.real.std(0, ddof=1) / np.sqrt(len(b)), b.imag.std(0, ddof=1) / np.sqrt(len(b))


@lru_cache(maxsize=None)
def _article_walk(diameter):
    return _walk(diameter / 2, D, np.full(30, G), DT, FLIP, 0.0, T1, T2, 110)


def _bloch(flip, phase_deg, tr, t1, t2):
    """Steady state of pulse-then-relax for one spin without a gradient: ``x = E (R x) + (0, 0, 1 - E1)``, with the
    right-handed rotation ``R`` about the axis ``(cos p, sin p, 0)`` (the ``M+`` of the result)."""
    f, p = np.deg2rad(flip), np.deg2rad(phase_deg)
    ax = np.array([np.cos(p), np.sin(p), 0.0])
    cross = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    turn = np.eye(3) * np.cos(f) + np.sin(f) * cross + (1 - np.cos(f)) * np.outer(ax, ax)
    e1, e2 = np.exp(-tr / t1), np.exp(-tr / t2)
    A = np.diag([e2, e2, e1]) @ turn
    x = np.linalg.solve(np.eye(3) - A, np.array([0.0, 0.0, 1 - e1]))
    return x[0] + 1j * x[1]


def _pore(diameter, shape="cylinder", **kw):
    return MatrixPore(shape, diameter, D, **kw)


def _article(diameter, shape="cylinder", phase_deg=0.0, **kw):
    return _pore(diameter, shape).steady_state((G, TAU), DT, TR, FLIP, T1, T2, phase_deg, **kw)


# ------------------------------------------------------------------------------------------------ the table
@pytest.mark.parametrize("diameter,want", [(0.5e-6, 0.025701), (2e-6, 0.025653), (5e-6, 0.024720),
                                           (10e-6, 0.021131), (30e-6, 0.011893)])
def test_the_hand_checked_table(diameter, want):
    r = _article(diameter)
    assert abs(r.signal) == pytest.approx(want, abs=1.5e-6)
    assert r.signal.real == pytest.approx(0.0, abs=1e-9)          # phase 0: the echo is along +y
    assert r.n_winding == 24 and r.winding_truncation < 1e-6
    assert r.mode_info.truncation_error <= r.target_error


def test_free_water_of_the_table_is_the_states_value():
    assert abs(_epg(D)) == pytest.approx(0.008457, abs=1e-6)


# ------------------------------------------------------------------------------------------------ limits
@pytest.mark.parametrize("shape", ["plane", "cylinder", "sphere"])
@pytest.mark.parametrize("phase_deg,flip", [(0.0, 24.0), (30.0, 60.0)])
def test_a_narrow_pore_is_the_states_without_diffusion(shape, phase_deg, flip):
    """0.5 um in 28 ms: the walls hold the phase of each molecule, diffusion does nothing, to 5e-7 of a signal of
    0.02 (what remains is the pore's own tiny dephasing, 2e-7 here)."""
    r = _pore(0.5e-6, shape).steady_state((G, TAU), DT, TR, flip, T1, T2, phase_deg)
    assert abs(r.signal - _epg(0.0, phase_deg, flip)) < 5e-7


@pytest.mark.parametrize("shape,diameter", [("plane", 8e-6), ("cylinder", 5e-6), ("sphere", 5e-6)])
def test_a_pore_without_diffusion_is_the_states_without_diffusion_at_any_size(shape, diameter):
    """With D = 0 the pore's modes carry no decay and no mixing but the gradient's, whatever its size."""
    r = MatrixPore(shape, diameter, 0.0).steady_state((G, TAU), DT, TR, FLIP, T1, T2, 30.0)
    assert abs(r.signal - _epg(0.0, 30.0)) < 2e-6


def test_a_wide_pore_approaches_free_water_as_its_size_grows():
    """Planes of 50 and 100 um (D 0.2 um2/ms, 28 ms): the surface-to-volume ratio halves, and so does the distance to
    ``epg.steady_state``, which is 11.3 % at 100 um and 22.7 % at 50 um short of free water at the given tolerance."""
    free = _epg(D, 30.0)
    gap = {}
    for size, modes in ((50e-6, 70), (100e-6, 120)):
        r = _pore(size, "plane", n_modes=modes).steady_state((G, TAU), DT, TR, FLIP, T1, T2, 30.0,
                                                               target_error=1e-5)
        gap[size] = abs(r.signal - free) / abs(free)
    assert 0.09 < gap[100e-6] < 0.135
    assert gap[50e-6] / gap[100e-6] == pytest.approx(2.0, rel=0.15)


# ------------------------------------------------------------------------------------------------ molecules
@pytest.mark.parametrize("diameter", [5e-6, 10e-6])
def test_the_way_there_follows_the_molecules_period_by_period(diameter):
    """Real and imaginary part of the echo at every one of 110 repetitions from the equilibrium, in the error of
    the walk (max 4.5 of them; the error of one period is 1e-4 to 3e-4 at 5 um, up to 5e-4 at 10 um)."""
    mean, err_re, err_im = _stat(_article_walk(diameter))
    ref = _pore(diameter).periods((G, TAU), DT, TR, FLIP, T1, T2, n_periods=110)
    assert err_re.max() < 6e-4 and err_im.max() < 6e-4
    assert np.max(np.abs((mean.real - ref.real) / err_re)) < 4.5
    assert np.max(np.abs((mean.imag - ref.imag) / err_im)) < 4.5
    # and it is not a trivial agreement: the way there overshoots the steady state by more than 30 %
    assert np.abs(ref).max() > 1.3 * np.abs(ref[-1])


@pytest.mark.parametrize("diameter,want", [(5e-6, 0.024720), (10e-6, 0.021131)])
def test_the_solved_steady_state_follows_the_molecules(diameter, want):
    """The molecules' mean over repetitions 90 to 110 (still on the way by up to 2e-5: the solver's own repetitions
    give ``0.024730`` and ``0.021140`` there) against the solved value, in 4 of the walk's errors."""
    late, err_re, err_im = _stat(_article_walk(diameter), slice(89, None))
    assert max(err_re, err_im) < 1e-4
    solved = _article(diameter).signal
    assert abs(solved) == pytest.approx(want, abs=1.5e-6)
    assert abs(late.imag - solved.imag) < 4 * err_im + 2e-5
    assert abs(late.real - solved.real) < 4 * err_re


def test_an_oscillating_gradient_without_net_area_follows_the_molecules():
    """Four lobes of 7 steps, +g -g +g -g: no net area, so theta is zero and one solve is exact; at a phase of 30
    degrees and T1 100 ms (settled in 40 repetitions) the echo has a real and an imaginary part."""
    g = np.repeat([0.1, -0.1, 0.1, -0.1], 7)
    mean, err_re, err_im = _stat(_walk(2.5e-6, D, g, DT, FLIP, 30.0, 0.1, T2, 40))
    pore = _pore(5e-6)
    ref = pore.periods(g, DT, TR, FLIP, 0.1, T2, 30.0, n_periods=40)
    r = pore.steady_state(g, DT, TR, FLIP, 0.1, T2, 30.0)
    assert (r.n_winding, r.winding_truncation) == (1, 0.0)
    assert abs(ref[-1].real) > 5e-3 and abs(ref[-1].imag) > 5e-3
    assert abs(r.signal - ref[-1]) < 1e-5                           # 40 repetitions have settled
    assert max(err_re.max(), err_im.max()) < 6e-4
    assert np.max(np.abs((mean.real - ref.real) / err_re)) < 4.5
    assert np.max(np.abs((mean.imag - ref.imag) / err_im)) < 4.5


# ------------------------------------------------------------------------------------------------ solved vs repeated
@pytest.mark.parametrize("shape,diameter", [("plane", 6e-6), ("cylinder", 5e-6), ("sphere", 5e-6)])
def test_the_solved_steady_state_is_what_the_repetitions_settle_to(shape, diameter):
    pore = _pore(diameter, shape)
    solved = pore.steady_state((G, TAU), DT, TR, FLIP, T1, T2, 20.0)
    repeated = pore.periods((G, TAU), DT, TR, FLIP, T1, T2, 20.0, n_periods=700)
    assert abs(solved.signal - repeated[-1]) < 1e-9
    assert abs(repeated[-1] - repeated[-2]) < 1e-9
    assert abs(solved.signal) > 0.01
    assert 0.0 < solved.mz < 1.0


def test_a_waveform_and_the_tuple_of_the_same_gradient_agree_and_a_rest_is_a_rest():
    pore = _pore(5e-6)
    a = pore.steady_state((G, TAU), DT, TR, FLIP, T1, T2).signal
    b = pore.steady_state(np.full(30, G), DT, TR, FLIP, T1, T2).signal
    c = pore.steady_state(np.concatenate([np.full(30, G), np.zeros(9)]), DT, TR, FLIP, T1, T2).signal
    assert a == pytest.approx(b, abs=1e-12) and a == pytest.approx(c, abs=1e-12)


# ------------------------------------------------------------------------------------------------ the winding
def test_the_winding_over_the_voxel_is_a_mean_over_theta_and_its_truncation_is_measured():
    r24, r48 = _article(5e-6), _article(5e-6, n_winding=48)
    assert abs(r24.signal - r48.signal) < 1e-9
    assert r48.n_winding == 48
    with pytest.raises(ValueError, match="truncated.*n_winding"):
        _article(5e-6, n_winding=4)


def test_the_winding_matters_a_pore_at_the_origin_alone_is_not_the_voxel():
    """The solve at ``theta = 0`` alone (a pore at the origin, no winding) against the voxel's mean: 2.5 times the
    signal at 5 um (0.061 against 0.025)."""
    from dmipy_analytic.restricted import matrix_method as mm

    pore = _pore(5e-6, n_modes=(2, 2))                       # the basis the table's check settles on
    problem = mm._ssfp_problem(pore, (G, TAU), DT, TR, FLIP, T1, T2, 0.0, 24)
    origin = mm._ssfp_solve(pore, problem._replace(theta=np.zeros(1)))[0]
    assert abs(origin) > 2 * abs(_article(5e-6).signal)


# ------------------------------------------------------------------------------------------------ modes, inputs
@pytest.mark.parametrize("shape", ["cylinder", "sphere"])
def test_the_modes_are_checked_by_the_pores_rule_and_reported(shape):
    r = _article(10e-6, shape)
    assert isinstance(r.mode_info, ModeConvergence)
    assert r.mode_info.truncation_error <= r.target_error
    assert r.mode_info.n_modes != r.mode_info.comparison_modes
    tight = _pore(10e-6, shape).steady_state((G, TAU), DT, TR, FLIP, T1, T2, target_error=1e-8)
    assert tight.mode_info.n_modes >= r.mode_info.n_modes
    assert abs(tight.signal - r.signal) < 1e-6


def test_a_fixed_pair_that_is_too_small_warns_and_a_plane_with_too_few_cosines_raises():
    with pytest.warns(UserWarning, match="exceeding target_error"):
        _pore(10e-6, n_modes=(1, 1)).steady_state((G, TAU), DT, TR, FLIP, T1, T2)
    with pytest.raises(ValueError, match="plane's steady state"):
        _pore(100e-6, "plane", n_modes=8).steady_state((G, TAU), DT, TR, FLIP, T1, T2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _pore(5e-6, "plane").steady_state((G, TAU), DT, TR, FLIP, T1, T2)           # settled: silent


def test_a_waveform_without_a_gradient_is_the_relaxation_alone():
    r = _pore(5e-6).steady_state(np.zeros(30), DT, TR, FLIP, T1, T2)
    assert r.signal == pytest.approx(_bloch(FLIP, 0.0, TR, T1, T2), abs=1e-9)
    assert r.mode_info is None and r.n_winding == 1


@pytest.mark.parametrize("args,match", [
    (((G, 13.57e-3), DT, TR, FLIP, T1, T2), "whole number of steps"),
    (((G, TAU), DT, 10e-3, FLIP, T1, T2), "longer than TR"),
    (((G, TAU, 1.0), DT, TR, FLIP, T1, T2), "is \\(G, tau\\)"),
    ((np.ones((3, 3)), DT, TR, FLIP, T1, T2), "1-D array"),
    (((G, TAU), DT, TR, FLIP, 0.0, T2), "T1"),
    (((G, TAU), DT, -TR, FLIP, T1, T2), "TR"),
])
def test_inputs_are_refused_by_name(args, match):
    with pytest.raises(ValueError, match=match):
        _pore(5e-6).steady_state(*args)


def test_periods_refuse_a_nonpositive_count_and_the_annulus_is_not_solved():
    from dmipy_analytic.restricted.matrix_method import AnnulusPore

    with pytest.raises(ValueError, match="n_periods"):
        _pore(5e-6).periods((G, TAU), DT, TR, FLIP, T1, T2, n_periods=0)
    with pytest.raises(ValueError, match="plane, a cylinder and a sphere"):
        AnnulusPore(8e-6, 4e-6, D).steady_state((G, TAU), DT, TR, FLIP, T1, T2)
