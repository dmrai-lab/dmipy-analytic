"""The pathways of the steady state by their shape: ``steady_state_pathways`` against ``steady_state``, the pathway
enumeration and ``steady_state_by_b``.

Units are SI as in ``steady_state``. Two sets of settings: the one of ``test_epg_by_b`` (52 mT/m for 13.56 ms every 28 ms,
T1 600 ms, T2 40 ms) where a pathway is long lived and only the largest are returned, and a short T2, where the pathways
that pass few repetitions across the field carry the signal and the sum can be held to the engine closely.
"""
import numpy as np
import pytest

from dmipy_analytic import epg
from dmipy_analytic.constants import GAMMA

TR, TAU, T1, T2 = 28e-3, 13.56e-3, 0.6, 0.04
Q = GAMMA * 0.052 * TAU
T2_SHORT = 0.01


def _signal(flip, t2, phase=0.0):
    return epg.steady_state(flip, TR, TAU, Q, 0.0, T1, t2, phase_deg=phase, tol=1e-10).signal


@pytest.fixture(scope="module")
def short_t2():
    """One result per flip angle at a short T2: up to 6 repetitions across the field, to a millionth of the signal."""
    return {flip: epg.steady_state_pathways(flip, TR, TAU, Q, T1, T2_SHORT, 3, min_share=1e-6)
            for flip in (20.0, 90.0, 160.0)}


# ------------------------------------------------------------------------------------------------ the waveform
def test_waveforms_are_joined_up_to_one_overall_sign_and_the_ends_along_the_field():
    key = epg.waveform_key
    assert key((-1, 0, 1)) == key((1, 0, -1)) == (1, 0, -1)
    assert key((-1, 1, 1, -1)) == (1, -1, -1, 1)
    assert key((0, 0, 1, -1, 0)) == (1, -1)                    # before the first and after the last across the field
    assert key((0, -1, 0, 0, 1, 0, 0)) == (1, 0, 0, -1)
    assert key((0, 0)) == ()
    # one overall sign, not one per run: a waveform whose second half has the other sign is another waveform
    assert key((1, 0, 1)) != key((1, 0, -1))


def test_repetitions_along_the_field_between_those_across_it_lengthen_the_waveform():
    key = epg.waveform_key
    assert len({key((1, -1)), key((1, 0, -1)), key((1, 0, 0, -1))}) == 3
    assert len(key((1, 0, 0, -1))) == 4


def test_the_waveform_refuses_a_value_that_is_no_sign():
    with pytest.raises(ValueError, match="signs"):
        epg.waveform_key((1, 2, -1))
    with pytest.raises(ValueError, match="signs"):
        epg.waveform_b((1, 2, -1), Q, TR, TAU)


# ------------------------------------------------------------------------------------------------ check (a)
@pytest.mark.parametrize("flip", [20.0, 90.0, 160.0])
def test_the_amplitudes_add_up_to_the_steady_state_within_the_stated_rest(short_t2, flip):
    res = short_t2[flip]
    want = _signal(flip, T2_SHORT)
    assert res.signal == pytest.approx(want, rel=1e-9)
    got = sum(p.amplitude for p in res.pathways)
    rest = want - got
    assert res.rest == pytest.approx(rest, abs=1e-12 * abs(want))
    # what the returned pathways leave out is what the threshold dropped (complete pathways below the share) and
    # what was not followed or cut: both are stated, and the sum is held to the engine
    assert res.remainder == pytest.approx(rest - res.dropped_amplitude, abs=1e-12 * abs(want))
    assert abs(rest) < 5e-3 * abs(want)
    assert res.share == pytest.approx(1.0, abs=5e-3)
    assert abs(res.remainder) < 5e-3 * abs(want)
    assert abs(res.remainder) <= 2.0 * (res.unfollowed_magnitude + res.cut_magnitude + res.dropped_magnitude)


def test_a_larger_n_and_a_smaller_share_leave_less_of_the_signal_out():
    flip = 90.0
    want = abs(_signal(flip, 0.02))
    rests = [abs(epg.steady_state_pathways(flip, TR, TAU, Q, T1, 0.02, n, min_share=sh).remainder) / want
             for n, sh in ((1, 1e-4), (2, 1e-5), (3, 1e-6))]
    assert rests[0] > rests[1] > rests[2] and rests[2] < 5e-4


def test_the_stored_state_before_the_first_repetition_across_the_field_is_the_closed_sum():
    """``(1 - E1) sum_j (cos(flip) E1)^j`` over every time spent along the field, not a number of terms of it."""
    flip = 30.0
    res = epg.steady_state_pathways(flip, TR, TAU, Q, T1, T2_SHORT, 1, min_share=1e-3)
    e1, ca = np.exp(-TR / T1), np.cos(np.radians(flip))
    terms = (1.0 - e1) * (ca * e1) ** np.arange(2000)
    assert res.leading == pytest.approx(terms.sum(), rel=1e-12)
    assert res.leading > 3.0 * terms[0]                      # one term (the last recovery alone) is far from it


# ------------------------------------------------------------------------------------------------ the enumeration
def test_each_waveform_is_the_eps_P_of_an_enumerated_pathway_with_its_amplitude():
    """Every pathway that passes six repetitions, from ``enumerate_pathways`` of six pulses (relaxation applied here, the
    store before the first repetition across the field as the closed sum): the same waveform as ``Pathway.eps_P`` with one
    sample per repetition and the same amplitude (the signal is read conjugated where it ends in ``F-``)."""
    flip, phase, t2, reps = 70.0, 25.0, 0.02, 6
    res = epg.steady_state_pathways(flip, TR, TAU, Q, T1, t2, 3, min_share=1e-9, phase_deg=phase)
    mine = {tuple(int(x) for x in p.waveform): p.amplitude for p in res.pathways}
    e2, e1 = np.exp(-TR / t2), np.exp(-TR / T1)
    events = []
    for i in range(reps):
        events += [epg.Pulse(flip, phase), epg.Winding(1, TR, readout=(i == reps - 1))]
    seen = 0
    enumerated = epg.enumerate_pathways(epg.Schedule(tuple(events)), threshold=0.0)
    for p in enumerated:
        if p.intervals[0][0] == "Z" or p.intervals[-1][0] == "Z":
            continue                                           # starts or ends along the field: another waveform
        wave = epg.waveform_key(p.eps_P(TR))                   # one overall sign out
        assert len(wave) == reps
        amp = p.eta * np.prod([e1 if st == "Z" else e2 for st, _ in p.intervals]) * res.leading
        amp = amp if p.final == "F+" else np.conj(amp)
        if abs(amp) < 1e-9 * abs(res.signal):
            continue
        assert wave in mine, wave
        assert mine[wave] == pytest.approx(amp, abs=1e-13)
        seen += 1
    assert seen >= 20
    assert {w for w in mine if len(w) == reps} <= {epg.waveform_key(p.eps_P(TR)) for p in enumerated}


def test_the_signs_of_every_waveform_add_up_to_nought_and_a_crossing_of_order_zero_is_seen_from_the_readout():
    """A constant gradient at a flip of 24 degrees (Tendler et al. 2025, Fig. 6): what is wound is unwound. By hand: out, stored,
    back to nought and one beyond, stored there, and back: ``(1, 0, -1, -1, 0, 1)``, its b that of the orders 0 to 1, 1, 1 to 0,
    0 to 1, 1 and 1 to 0."""
    tr = 28e-3
    q = GAMMA * 0.052 * tr
    res = epg.steady_state_pathways(24.0, tr, tr, q, T1, T2, 2, min_share=1e-4)
    waves = {tuple(int(x) for x in p.waveform): p for p in res.pathways}
    assert len(waves) > 1000 and all(sum(w) == 0 for w in waves)
    p = waves[(1, 0, -1, -1, 0, 1)]
    assert p.b == pytest.approx(q * q * tr * (4 / 3 + 2), rel=1e-12)
    assert (1, 0, -1, -1, 0, -1) not in waves


# ------------------------------------------------------------------------------------------------ check (b)
def test_the_b_of_each_waveform_binned_is_the_histogram_of_steady_state_by_b_where_it_is_complete():
    """TR = 3 tau and db = q^2 tau / 3 make every move a whole number of bins, so the bins are exact. A pathway of more
    than 2 n repetitions across the field has collected at least 8 (n + 1) bins (a pair at order zero and one costs 7 + 1),
    so below that the histogram holds them all."""
    tau, tr, t1, t2, q = 10e-3, 30e-3, 0.6, 0.008, 2.0e4
    db = q * q * tau / 3.0
    n, nb = 4, 800
    for flip in (45.0, 130.0):
        res = epg.steady_state_pathways(flip, tr, tau, q, t1, t2, n, min_share=1e-8, phase_deg=15.0)
        hist = np.zeros(nb, complex)
        for p in res.pathways:
            b = epg.waveform_b(p.waveform, q, tr, tau)
            assert p.b == pytest.approx(b, rel=1e-14)
            j = int(round(b / db))
            assert abs(b / db - j) < 1e-6
            if j < nb:
                hist[j] += p.amplitude
        ref = epg.steady_state_by_b(flip, tr, tau, q, t1, t2, (nb - 1) * db, db, phase_deg=15.0, tol=1e-10)
        complete = 8 * (n + 1)
        scale = abs(res.signal)
        np.testing.assert_allclose(hist[:complete], ref.amplitude[:complete], rtol=0.0, atol=1e-6 * scale)
        assert np.count_nonzero(np.abs(ref.amplitude[:complete]) > 1e-5 * scale) >= 6
        assert np.abs(ref.amplitude[:complete]).sum() > 0.2 * scale


def test_the_b_of_a_waveform_is_the_exponent_the_engine_applies():
    """A pathway that crosses the field three times and rests once at order one: the sum of the exponents
    ``EPGState.diffuse`` applies, order by order."""
    tau, tr, q = 10e-3, 30e-3, 2.0e4
    st = epg.EPGState(4)
    bF, bZ = st._b_over_interval(q, tr, tau)
    # F+ at 0 -> 1, Z at 1, F- at 1 -> 0 (F_-1)
    want = bF[4 + 0] + bZ[1] + bF[4 - 1]
    assert epg.waveform_b((1, 0, -1), q, tr, tau) == pytest.approx(want, rel=1e-14)
    assert epg.waveform_b((1, 0, -1), q, tr, tau, b_of_one=7.0) == pytest.approx(14.0, rel=1e-14)


# ------------------------------------------------------------------------------------------------ check (c)
def test_the_two_transverse_repetition_family_falls_by_e1_cos_flip_per_storage_time():
    """``n = 1``: ``F+``, a stay along the field of ``j`` repetitions at order one, ``F-``. From one storage time to the
    next the amplitude is multiplied by ``exp(-TR/T1) cos(flip)`` (the stored state is tipped and relaxes once more)."""
    flip = 60.0
    res = epg.steady_state_pathways(flip, TR, TAU, Q, T1, T2, 1, min_share=1e-12)
    family = {len(p.waveform) - 2: p for p in res.pathways}
    assert len(family) == len(res.pathways) and all(p.n_across == 2 for p in res.pathways)
    for j, p in family.items():
        assert tuple(p.waveform) == (1,) + (0,) * j + (-1,)
    assert sorted(family) == list(range(max(family) + 1)) and max(family) > 30
    ratio = np.exp(-TR / T1) * np.cos(np.radians(flip))
    for j in range(1, max(family)):
        assert family[j + 1].amplitude == pytest.approx(family[j].amplitude * ratio, rel=1e-11)
    assert family[1].amplitude != pytest.approx(family[0].amplitude * ratio, rel=1e-3)   # j = 0 is not along the field
    assert res.longest == max(family) + 2


# ------------------------------------------------------------------------------------------------ what is stated
def test_the_result_states_what_it_carries_and_what_it_leaves_out():
    res = epg.steady_state_pathways(60.0, TR, TAU, Q, T1, T2, 2, min_share=1e-3)
    mags = [abs(p.amplitude) for p in res.pathways]
    assert mags == sorted(mags, reverse=True)
    assert min(mags) >= 1e-3 * abs(res.signal)
    assert res.longest == max(p.span for p in res.pathways) and res.longest > 4
    assert all(p.n_across <= 4 and p.n_across % 2 == 0 for p in res.pathways)
    assert res.dropped_count > 0 and res.dropped_magnitude > 0 and res.cut_count > 0
    assert res.share == pytest.approx(sum(p.amplitude for p in res.pathways) / res.signal)
    kept = sum(mags)
    assert res.share_magnitude == pytest.approx(kept / (kept + res.dropped_magnitude))
    assert 0.0 < res.share_magnitude <= 1.0
    # a lower share returns more of them and drops less
    more = epg.steady_state_pathways(60.0, TR, TAU, Q, T1, T2, 2, min_share=1e-4)
    assert len(more.pathways) > len(res.pathways) and more.dropped_magnitude < res.dropped_magnitude


@pytest.mark.parametrize("kwargs,match", [
    (dict(n=0), "n must be"), (dict(n=1.5), "n must be"), (dict(min_share=0.0), "min_share"),
    (dict(min_share=float("nan")), "finite"), (dict(T2=0.0), "T2"), (dict(T1=None), "T1"), (dict(TR=0.0), "TR"),
])
def test_unphysical_settings_are_refused_by_name(kwargs, match):
    args = dict(flip_deg=60.0, TR=TR, tau=TAU, q=Q, T1=T1, T2=T2, n=1, min_share=1e-2)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        epg.steady_state_pathways(**args)


def test_too_many_branches_at_once_are_refused_by_name():
    with pytest.raises(ValueError, match="max_states"):
        epg.steady_state_pathways(60.0, TR, TAU, Q, T1, T2, 3, min_share=1e-6, max_states=50)
