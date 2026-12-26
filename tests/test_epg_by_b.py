"""The steady state taken apart by b: ``steady_state_by_b`` against ``steady_state`` and the pathway enumeration.

Units are SI, as in ``steady_state`` (b in s/m^2); ``MS_UM2`` turns ms/um^2 into them and ``D_UM2_MS`` um^2/ms into
m^2/s. The settings are those of Tendler et al. 2025 (doi:10.1038/s41598-025-87377-x): 52 mT/m for 13.56 ms every
28 ms, T1 600 ms, T2 40 ms.
"""
import numpy as np
import pytest

from dmipy_analytic import epg
from dmipy_analytic.constants import GAMMA

MS_UM2 = 1e9
D_UM2_MS = 1e-9
TR, TAU, T1, T2 = 28e-3, 13.56e-3, 0.6, 0.04
Q = GAMMA * 0.052 * TAU


@pytest.fixture(scope="module")
def by_b():
    """One result per flip angle, b to 150 ms/um^2 in bins of 0.02 ms/um^2, a tight stopping tolerance."""
    return {flip: epg.steady_state_by_b(flip, TR, TAU, Q, T1, T2, 150 * MS_UM2, 0.02 * MS_UM2, tol=1e-9)
            for flip in (20.0, 90.0, 160.0)}


# ------------------------------------------------------------------------------------------------ check 1
@pytest.mark.parametrize("flip", [20.0, 90.0, 160.0])
@pytest.mark.parametrize("D", [0.0, 0.05, 0.2, 1.0])
def test_the_sum_over_b_is_the_steady_state(by_b, flip, D):
    """``sum(amplitude exp(-b D))`` is ``steady_state(...).signal`` at every D, to the bin error the result states
    (and a stopping error far below it): the same sequence, one diffusion, two roads."""
    res = by_b[flip]
    want = epg.steady_state(flip, TR, TAU, Q, D * D_UM2_MS, T1, T2).signal
    got = res.signal(D * D_UM2_MS)
    assert abs(got - want) <= 1e-6 * abs(res.signal_without_diffusion) + 3 * abs(res.bin_error(D * D_UM2_MS))


@pytest.mark.parametrize("flip", [20.0, 90.0, 160.0])
def test_the_whole_amplitude_with_what_lies_beyond_is_the_signal_without_diffusion(by_b, flip):
    res = by_b[flip]
    want = epg.steady_state(flip, TR, TAU, Q, 0.0, T1, T2).signal
    assert abs(res.signal_without_diffusion - want) <= 1e-7 * abs(want)


def test_what_lies_beyond_b_max_is_returned_and_not_dropped():
    """With b_max at 5 ms/um^2 most of the stimulated-echo amplitude of a 20 degree flip has collected more than
    that: it is in ``beyond``, and the sum with it is still the signal at D = 0."""
    res = epg.steady_state_by_b(20.0, TR, TAU, Q, T1, T2, 5 * MS_UM2, 0.05 * MS_UM2, tol=1e-9)
    want = epg.steady_state(20.0, TR, TAU, Q, 0.0, T1, T2).signal
    assert abs(res.beyond) > 0.2 * abs(want)
    assert abs(res.amplitude.sum() + res.beyond - want) <= 1e-7 * abs(want)
    assert abs(res.amplitude.sum() - want) > 0.2 * abs(want)


# ------------------------------------------------------------------------------------------------ check 2
def _ramp_mean_square(kappa, nodes=16):
    """Mean of (kappa + s)^2 over the ramp s in 0..1, by Gauss-Legendre quadrature."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    return float(np.sum(0.5 * w * (kappa + 0.5 * (x + 1.0)) ** 2))


def _b_of_labels(labels, q, tr, tau):
    """The b of a pathway of ``enumerate_pathways`` and the number of intervals it spent transverse, from its
    labels alone: the walk of the folded order, each interval a ramp of one order and a rest at the next."""
    k, b, n_perp = 0, 0.0, 0
    for st in labels:
        kappa = {"F+": k, "F-": -k, "Z": k}[st]
        if st == "Z":
            b += q * q * k * k * tr
        else:
            b += q * q * (tau * _ramp_mean_square(kappa) + (tr - tau) * (kappa + 1) ** 2)
            n_perp += 1
        k = k if st == "Z" else (k + 1 if st == "F+" else (k - 1 if k >= 1 else 1))
    return b, n_perp


def _is_the_partner_twin(labels):
    """``enumerate_pathways`` lists the step from the store at order zero to the transverse plane twice, as ``F+`` and
    as its conjugate partner ``F-``, which are one hermitian coherence: the second of them follows a ``Z`` at order
    zero by an ``F-`` at order zero."""
    k = 0
    for i, st in enumerate(labels):
        if st == "F-" and k == 0 and i > 0 and labels[i - 1] == "Z":
            return True
        k = k if st == "Z" else (k + 1 if st == "F+" else (k - 1 if k >= 1 else 1))
    return False


def test_four_repetitions_from_equilibrium_are_the_enumerated_pathways():
    """Every enumerated pathway of four repetitions (without longitudinal relaxation, transverse relaxation by the
    number of repetitions it spends across the field) put at the b it has collected, against the histogram after four
    repetitions. TR = 3 tau and db = q^2 tau / 3 make every move a whole number of bins, so the bins are exact."""
    tau, tr, t2, flip, phase = 10e-3, 30e-3, 0.03, 70.0, 20.0
    q = 2.0e4
    db = q * q * tau / 3.0
    events = []
    for _ in range(4):
        events += [epg.Pulse(flip, phase), epg.Winding(1, tr, True)]
    paths = [p for p in epg.enumerate_pathways(epg.Schedule(tuple(events)), threshold=0.0) if p.readout_idx == 3]
    want = np.zeros(800, complex)
    for p in paths:
        labels = [st for st, _ in p.intervals]
        if _is_the_partner_twin(labels):
            continue
        b, n_perp = _b_of_labels(labels, q, tr, tau)
        amp = p.eta * np.exp(-n_perp * tr / t2)
        # F_0 = (F+ at order zero) + conj(F- at order zero)
        want[int(round(b / db))] += amp if labels[-1] == "F+" else np.conj(amp)
    res = epg.steady_state_by_b(flip, tr, tau, q, np.inf, t2, 799 * db, db, phase_deg=phase, repetitions=4)
    assert res.repetitions == 4 and len(res.b) == 800
    np.testing.assert_allclose(res.amplitude, want, rtol=0.0, atol=1e-10)
    assert abs(res.beyond) < 1e-12
    assert np.abs(want).sum() > 0.02 and np.count_nonzero(np.abs(want) > 1e-6) >= 5


# ------------------------------------------------------------------------------------------------ check 3
def test_stimulated_echoes_alone_fall_by_t1_and_the_flip_and_step_by_k_squared_q_squared_tr():
    """With T2 so short that only the pathways that spend two repetitions across the field survive, the signal is
    the stimulated echo: one repetition out, m repetitions stored at order k = 1, one back. It sits at
    ``b_out + b_back + m k^2 q^2 TR`` with the amplitudes falling by ``exp(-TR/T1) cos(flip)`` per step."""
    flip, t1, t2 = 40.0, 0.5, 2e-3
    tau, tr, q = 10e-3, 30e-3, 2.0e4
    db = q * q * tau / 3.0
    res = epg.steady_state_by_b(flip, tr, tau, q, t1, t2, 400 * db, db, tol=1e-12)
    # out from order 0: ramp 0..1 mean square 1/3, then rest at 1; back from order 1 (conjugate side): ramp to 0
    b_out = q * q * (tau / 3.0 + (tr - tau))
    b_back = q * q * (tau / 3.0)
    step = q * q * tr                                     # k = 1
    big = np.flatnonzero(np.abs(res.amplitude) > 1e-9 * np.abs(res.amplitude).max())
    where = res.b[big]
    m = np.arange(len(where))
    np.testing.assert_allclose(where, b_out + b_back + m * step, rtol=1e-9)
    # m = 0 (no repetition stored) is the two transverse repetitions back to back, not a stimulated echo
    ratios = res.amplitude[big][2:] / res.amplitude[big][1:-1]
    np.testing.assert_allclose(ratios, np.exp(-tr / t1) * np.cos(np.radians(flip)), rtol=1e-4)
    assert len(big) >= 30


# ------------------------------------------------------------------------------------------------ check 4
def test_the_mean_b_is_the_derivative_of_the_steady_state_at_zero_diffusion():
    """``sum(amplitude b)`` is minus the derivative of the signal with respect to D at D = 0 (the split between two
    bins keeps the first moment exactly). The derivative is a one-sided difference of second order, from D = h and 2h
    and the value at 0."""
    flip = 90.0
    res = epg.steady_state_by_b(flip, TR, TAU, Q, T1, T2, 900 * MS_UM2, 0.1 * MS_UM2, tol=1e-12)
    h = 2e-5 * D_UM2_MS
    f0, f1, f2 = (epg.steady_state(flip, TR, TAU, Q, d, T1, T2).signal for d in (0.0, h, 2 * h))
    slope = (4 * f1 - 3 * f0 - f2) / (2 * h)
    first_moment = np.sum(res.amplitude * res.b)
    assert abs(res.beyond) < 1e-6 * abs(f0)
    assert abs(-slope - first_moment) <= 1e-5 * abs(first_moment)


def test_the_mean_b_holds_for_a_split_that_is_never_a_whole_bin():
    """Same, with a bin of 0.37 of the b of one repetition: every move is split, and the first moment is kept."""
    flip = 160.0
    db = 0.37 * Q * Q * TR
    res = epg.steady_state_by_b(flip, TR, TAU, Q, T1, T2, 600 * MS_UM2, db, tol=1e-12)
    h = 2e-5 * D_UM2_MS
    f0, f1, f2 = (epg.steady_state(flip, TR, TAU, Q, d, T1, T2).signal for d in (0.0, h, 2 * h))
    slope = (4 * f1 - 3 * f0 - f2) / (2 * h)
    assert abs(res.beyond) < 1e-6 * abs(f0)
    assert abs(-slope - np.sum(res.amplitude * res.b)) <= 1e-5 * abs(slope)


# ------------------------------------------------------------------------------------------------ the bin error
def test_the_bin_error_is_the_one_the_result_states():
    """With a coarse bin the sum over b exceeds the exact signal by ``D^2 split_variance / 2`` (the added variance of
    the splits, which keep the mean), and does so to within a few per cent of itself at small D."""
    flip, D = 90.0, 0.01 * D_UM2_MS
    res = epg.steady_state_by_b(flip, TR, TAU, Q, T1, T2, 300 * MS_UM2, 0.9 * MS_UM2, tol=1e-12)
    want = epg.steady_state(flip, TR, TAU, Q, D, T1, T2).signal
    err = res.signal(D) - want
    assert abs(res.bin_error(D)) > 1e-5 * abs(want)
    assert abs(err - res.bin_error(D)) <= 0.05 * abs(res.bin_error(D))


# ------------------------------------------------------------------------------------------------ check 5
def test_a_gradient_that_winds_nothing_costs_b_of_one_per_repetition_across_the_field():
    """Oscillating gradient: every transverse state pays ``b_of_one`` per repetition, the stored ones nothing, a
    spoiler winds one order without diffusion. Against ``steady_state``'s own solve of exactly that repetition
    (pulse, the factor on F alone, the winding, relaxation), 0.3507 ms/um^2 a repetition, TR 25 ms, flip 24."""
    flip, tr, b1 = 24.0, 25e-3, 0.3507 * MS_UM2
    res = epg.steady_state_by_b(flip, tr, 0.0, 0.0, T1, T2, 150 * MS_UM2, 0.02 * MS_UM2, b_of_one=b1, tol=1e-9)
    for D in (0.0, 0.1, 0.5, 2.0):
        def repeat(st, D=D):
            st.pulse(flip)
            st.F *= np.exp(-D * D_UM2_MS * b1)
            st.shift(1)
            st.relax(tr, T1, T2)
            return st
        want = epg._solve_at(res.n_orders, repeat).signal
        assert abs(res.signal(D * D_UM2_MS) - want) <= 1e-6 * abs(res.signal_without_diffusion) \
            + 3 * abs(res.bin_error(D * D_UM2_MS))


# ------------------------------------------------------------------------------------------------ the rules
def test_the_orders_are_those_steady_state_takes_and_are_stated():
    for flip, T2_ in ((90.0, 0.04), (90.0, 0.4)):
        res = epg.steady_state_by_b(flip, TR, TAU, Q, T1, T2_, 20 * MS_UM2, 0.5 * MS_UM2)
        assert res.n_orders == epg.steady_state(flip, TR, TAU, Q, 0.0, T1, T2_).n_orders


def test_a_histogram_that_has_not_settled_is_refused_by_name():
    with pytest.raises(ValueError, match="max_repetitions"):
        epg.steady_state_by_b(20.0, TR, TAU, Q, T1, T2, 20 * MS_UM2, 0.5 * MS_UM2, max_repetitions=5)


def test_the_stopping_rule_is_met_and_stated():
    res = epg.steady_state_by_b(90.0, TR, TAU, Q, T1, T2, 50 * MS_UM2, 0.5 * MS_UM2, tol=1e-7)
    assert res.change <= res.tol == 1e-7 and 1 < res.repetitions < 2000


@pytest.mark.parametrize("bad", [dict(T1=None), dict(T2=0.0), dict(db=0.0), dict(b_max=-1.0), dict(b_of_one=-1.0)])
def test_unphysical_settings_are_refused(bad):
    args = dict(flip_deg=90.0, TR=TR, tau=TAU, q=Q, T1=T1, T2=T2, b_max=10 * MS_UM2, db=0.5 * MS_UM2)
    args.update(bad)
    with pytest.raises(ValueError):
        epg.steady_state_by_b(**args)


def test_the_exponent_of_diffuse_is_the_b_the_histogram_moves_by():
    """``diffuse`` multiplies by ``exp(-D b)`` with the ``b`` that ``steady_state_by_b`` moves a histogram by."""
    st = epg.EPGState(6)
    st.F = np.arange(1, 14) * (1 + 0.5j)
    st.Z = np.arange(1, 8) * (1 - 0.25j)
    bF, bZ = st._b_over_interval(Q, TR, TAU)
    D = 0.3 * D_UM2_MS
    out = st.copy().diffuse(D, Q, TR, TAU)
    np.testing.assert_allclose(out.F, st.F * np.exp(-D * bF), rtol=1e-14)
    np.testing.assert_allclose(out.Z, st.Z * np.exp(-D * bZ), rtol=1e-14)
