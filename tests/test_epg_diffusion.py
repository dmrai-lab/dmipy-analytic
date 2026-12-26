"""Diffusion and motion in the configuration states, and the steady state solved from the map over one TR.

The independent road is free molecules, moved, turned and relaxed one by one (``_walk`` below, which shares no
arithmetic with ``EPGState``): a spin carries the transverse magnetisation ``m = Mx + i My`` and ``Mz``, a
gradient lobe winds ``m`` by ``exp(+i q z)`` (z the position at the time, ``q`` per order), the pulse is a
right-handed rotation about an axis in the transverse plane, and the walk is a Gaussian step with the drift.
The orders of the state are read from the molecules as ``F_k = mean(m exp(-i k q z))``, so ``F_0`` is the plain
mean of ``m``.

Open point, by name: the closed solution of Freed et al. 2001 (acceptance 1 of the diffusion ticket) is not
derived here and is not reconstructed from memory, so no test uses it. The solved steady state is held against
the molecules instead.
"""
import numpy as np
import pytest

from dmipy_analytic.epg import EPGState, steady_state

# Tendler et al. 2020 settings of the hand-checked table: T1 568 ms, TR 28.2 ms, tau 13.56 ms, q 300 per cm
T1, TR, TAU, Q = 0.568, 28.2e-3, 13.56e-3, 3.0e4


def _random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    st = EPGState(n)
    st.F = rng.normal(size=2 * n + 1) + 1j * rng.normal(size=2 * n + 1)
    st.Z = rng.normal(size=n + 1) + 1j * rng.normal(size=n + 1)
    return st


# ------------------------------------------------------------------------------------------------ the factors
def _ramp_mean(fn, k, nodes=24):
    """Mean over the ramp s in 0..1 of fn(k + s), by Gauss-Legendre quadrature (no polynomial formula)."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    return float(np.sum(0.5 * w * fn(k + 0.5 * (x + 1.0))))


@pytest.mark.parametrize("tau", [None, 0.0, 3e-3, 10e-3])
def test_diffusion_factors_are_the_integrals_of_the_order_squared(tau):
    """Each order's factor against a quadrature of ``k(t)^2`` over the interval, signed k included: a state of
    order -3 wound to -2 goes by the same line as one of order 4 wound to 5."""
    D, dt, n = 1.7e-9, 12e-3, 5
    st = EPGState(n)
    st.F[:] = 1.0
    st.Z[:] = 1.0
    st.diffuse(D, Q, dt, tau)
    for k in range(-n, n + 1):
        if tau is None:
            want = k * k * dt
        else:
            want = _ramp_mean(lambda x: x * x, k) * tau + (k + 1) ** 2 * (dt - tau)
        assert st.F[n + k].real == pytest.approx(np.exp(-D * Q * Q * want), rel=1e-12), k
    for k in range(n + 1):                                     # stored: order k stays, whatever tau is
        assert st.Z[k].real == pytest.approx(np.exp(-D * Q * Q * k * k * dt), rel=1e-12), k


@pytest.mark.parametrize("tau", [None, 3e-3, 10e-3])
def test_motion_factors_are_the_integrals_of_the_order(tau):
    v, dt, n = 2.5e-3, 12e-3, 5
    st = EPGState(n)
    st.F[:] = 1.0
    st.Z[:] = 1.0
    st.move(v, Q, dt, tau)
    for k in range(-n, n + 1):
        want = k * dt if tau is None else _ramp_mean(lambda x: x, k) * tau + (k + 1) * (dt - tau)
        assert st.F[n + k] == pytest.approx(np.exp(-1j * Q * v * want), abs=1e-12), k
    for k in range(n + 1):
        assert st.Z[k] == pytest.approx(np.exp(-1j * Q * v * k * dt), abs=1e-12), k


def test_zero_speed_changes_nothing_to_the_last_digit():
    st = _random_state(6)
    before = (st.F.copy(), st.Z.copy())
    st.move(0.0, Q, TR, TAU)
    assert np.array_equal(st.F, before[0]) and np.array_equal(st.Z, before[1])
    st.diffuse(0.0, Q, TR, TAU)                                 # no diffusion is no change either
    assert np.array_equal(st.F, before[0]) and np.array_equal(st.Z, before[1])


def test_a_whole_number_of_windings_during_a_stored_interval_changes_nothing():
    """A pattern displaced by a whole wavelength is the same pattern: ``q v dt = 2 pi`` over a stored interval."""
    st = _random_state(6)
    before = (st.F.copy(), st.Z.copy())
    v, dt = 2.0 * np.pi / (Q * 20e-3), 20e-3
    st.move(v, Q, dt, None)
    np.testing.assert_allclose(st.F, before[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(st.Z, before[1], rtol=1e-12, atol=1e-12)


def test_diffusion_and_motion_in_one_interval_do_not_depend_on_the_order_of_the_calls():
    a, b = _random_state(8, 3), _random_state(8, 3)
    a.diffuse(1e-9, Q, TR, TAU).move(1.5e-3, Q, TR, TAU)
    b.move(1.5e-3, Q, TR, TAU).diffuse(1e-9, Q, TR, TAU)
    np.testing.assert_allclose(a.F, b.F, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(a.Z, b.Z, rtol=1e-13, atol=1e-15)


def test_a_plain_spin_echo_carries_the_phase_q_v_delta():
    """Excite, wind, refocus, wind: at the echo the phase against the same echo at rest is ``+q v Delta``, with
    Delta the time between the two lobes (their starts, the interval length) and the sign of ``move``'s
    docstring: the 180 conjugates the first lobe's phase ``q z1`` and the second adds ``q z2``."""
    v, dt, tau = 4e-3, 20e-3, 5e-3
    out = {}
    for speed in (0.0, v, -v):
        st = EPGState.equilibrium(4)
        st.pulse(90.0, 0.0)
        for flip in (None, 180.0):
            if flip is not None:
                st.pulse(flip, 90.0)
            st.move(speed, Q, dt, tau)
            st.shift(1)
        out[speed] = st.signal
    assert abs(out[0.0]) > 0.5
    for speed in (v, -v):
        assert np.angle(out[speed] / out[0.0]) == pytest.approx(
            np.angle(np.exp(1j * Q * speed * dt)), abs=1e-12)
        assert abs(out[speed]) == pytest.approx(abs(out[0.0]), rel=1e-12)


def test_invalid_intervals_are_refused_by_name():
    st = EPGState.equilibrium(3)
    with pytest.raises(ValueError, match="tau"):
        st.diffuse(1e-9, Q, 5e-3, 6e-3)
    with pytest.raises(ValueError, match="dt"):
        st.move(1e-3, Q, -1.0)
    with pytest.raises(ValueError, match="D"):
        st.diffuse(-1e-9, Q, 5e-3)
    with pytest.raises(ValueError, match="v"):
        st.move(float("nan"), Q, 5e-3)


# ------------------------------------------------------------------------------------------------ the molecules
def _walk(flip, TRs, tau, q, D, t1, t2, speeds, n_mol, seed=1, substeps=4):
    """Free molecules through ``len(speeds)`` repetitions of pulse -> gradient lobe (``tau``) -> rest -> relaxation.

    Returns ``mean(m)`` at the end of every repetition (the order-zero ``F``, uniform positions) as complex.
    Positions start stratified over one wavelength ``2 pi / q``, which is the same as uniform over many.
    """
    rng = np.random.default_rng(seed)
    z = (np.arange(n_mol) + 0.5) / n_mol * (2.0 * np.pi / q)
    m = np.zeros(n_mol, np.complex128)
    mz = np.ones(n_mol)
    a = np.radians(flip)
    ca, sa = np.cos(a), np.sin(a)
    e2, e1 = np.exp(-TRs / t2), np.exp(-TRs / t1)
    out = []
    for v in speeds:
        # right-handed rotation by `a` about x (B1 phase 0): y -> y cos a - z sin a, z -> z cos a + y sin a
        my, mz = m.imag * ca - mz * sa, mz * ca + m.imag * sa
        m = m.real + 1j * my
        d = tau / substeps
        phase = np.zeros(n_mol)
        for _ in range(substeps):
            z1 = z + v * d + np.sqrt(2.0 * D * d) * rng.standard_normal(n_mol)
            phase += (q / tau) * d * 0.5 * (z + z1)
            z = z1
        m = m * np.exp(1j * phase)
        z = z + v * (TRs - tau) + np.sqrt(2.0 * D * (TRs - tau)) * rng.standard_normal(n_mol)
        m = m * e2
        mz = 1.0 + (mz - 1.0) * e1
        out.append(m.mean())
    return np.array(out)


def _states(flip, TRs, tau, q, D, t1, t2, speeds, sign=1.0, n=140):
    """The same repetitions as configuration states, with ``sign`` times the speed (-1 is the planted fault)."""
    st = EPGState.equilibrium(n)
    out = []
    for v in speeds:
        st.pulse(flip, 0.0)
        st.diffuse(D, q, TRs, tau)
        st.move(sign * v, q, TRs, tau)
        st.shift(1)
        st.relax(TRs, t1, t2)
        out.append(st.signal)
    return np.array(out)


# Fig. 2 of Tendler et al. 2026: 40 mT/m for 6.5 ms, flip 30, TR 40 ms, D 1 um2/ms, T1 832, T2 110 ms; rest,
# 1.5 mm/s during a single TR, rest
GAMMA = 2.6752218744e8
J = dict(flip=30.0, TRs=40e-3, tau=6.5e-3, q=GAMMA * 0.040 * 6.5e-3, D=1e-9, t1=0.832, t2=0.110)
N_PER, JOLT_AT = 130, 40
N_MOL = 50_000


def _speeds(v):
    s = np.zeros(N_PER)
    s[JOLT_AT] = v
    return s


@pytest.fixture(scope="module")
def jolts():
    """Molecules and states for the jolt along (+), against (-) and no jolt, once for the module."""
    out = {}
    for name, v in (("rest", 0.0), ("along", 1.5e-3), ("against", -1.5e-3)):
        sp = _speeds(v)
        out[name] = (_walk(J["flip"], J["TRs"], J["tau"], J["q"], J["D"], J["t1"], J["t2"], sp, N_MOL, seed=7),
                     _states(J["flip"], J["TRs"], J["tau"], J["q"], J["D"], J["t1"], J["t2"], sp),
                     _states(J["flip"], J["TRs"], J["tau"], J["q"], J["D"], J["t1"], J["t2"], sp, sign=-1.0))
    return out


def _rms(a):
    return float(np.sqrt(np.mean(np.abs(a) ** 2)))


@pytest.mark.xdist_group("epg_jolts")      # the tests of the module fixture `jolts` share one worker, which builds it once
@pytest.mark.parametrize("name", ["rest", "along", "against"])
def test_the_states_follow_free_molecules_period_by_period_real_and_imaginary(jolts, name):
    """Rest, a jolt along the gradient and one against it, every period, real and imaginary part. The jolt moves
    the pattern by 60 um, most of a wavelength: a wrong sign puts the periods after it off by 10x the noise."""
    walked, states, flipped = jolts[name]
    scale = _rms(walked)
    assert scale > 5e-3                                               # a signal of about 0.02, not noise
    # 50,000 molecules: the sampling noise is 4e-4 rms (it falls as 1/sqrt(N): 2e-4 at 400,000)
    assert _rms((walked - states).real) < 7e-4 and _rms((walked - states).imag) < 7e-4
    assert np.max(np.abs(walked - states)) < 2.5e-3
    if name != "rest":
        after = slice(JOLT_AT + 1, JOLT_AT + 11)
        assert _rms((walked - states)[after]) < 8e-4
        assert _rms((walked - flipped)[after]) > 5 * _rms((walked - states)[after])   # the sign is seen


@pytest.mark.xdist_group("epg_jolts")
def test_a_jolt_along_and_against_are_not_the_same_signal(jolts):
    after = slice(JOLT_AT + 1, JOLT_AT + 11)
    assert _rms((jolts["along"][0] - jolts["against"][0])[after]) > 5e-3
    assert _rms((jolts["along"][1] - jolts["against"][1])[after]) > 5e-3


# ------------------------------------------------------------------------------------------------ the steady state
TABLE = [  # T2 (ms), flip, D (um2/ms), the states' signal as printed in the hand-checked table
    (19.8, 10, 0.0, 0.001876), (19.8, 40, 0.0, 0.005807), (60.0, 40, 0.0, 0.049636),
    (19.8, 40, 0.15, 0.005717), (60.0, 10, 0.15, 0.013746),
]


@pytest.mark.parametrize("t2,flip,D,want", TABLE)
def test_the_solved_steady_state_reproduces_the_hand_checked_table(t2, flip, D, want):
    """Tendler et al. 2020, T1 568 ms, TR 28.2 ms, tau 13.56 ms, q 300 per cm; D in um2/ms is 1e-9 m2/s."""
    r = steady_state(flip, TR, TAU, Q, D * 1e-9, T1, t2 * 1e-3)
    assert abs(r.signal) == pytest.approx(want, abs=6e-7)


def _repeat(st, flip, D, t2, v=None):
    st.pulse(flip, 0.0)
    st.diffuse(D, Q, TR, TAU)
    if v is not None:
        st.move(v, Q, TR, TAU)
    st.shift(1)
    st.relax(TR, T1, t2)
    return st


@pytest.mark.parametrize("t2,flip,D,v", [(60e-3, 10, 1.5e-10, None), (19.8e-3, 40, 1.5e-10, 2e-3), (110e-3, 25, 0.0, -1e-3)])
def test_the_solved_steady_state_is_a_fixed_point_of_one_repetition(t2, flip, D, v):
    """What `steady_state` returns is unchanged by one more repetition, whatever it took to get there: a state
    taken after a fixed number of repetitions (20, say) is not."""
    r = steady_state(flip, TR, TAU, Q, D, T1, t2, v=v)
    again = _repeat(r.state.copy(), flip, D, t2, v)
    np.testing.assert_allclose(again.F, r.state.F, rtol=0, atol=1e-12)
    np.testing.assert_allclose(again.Z, r.state.Z, rtol=0, atol=1e-12)


def test_the_repeated_state_agrees_with_the_solved_one():
    t2, flip, D = 60e-3, 10, 1.5e-10
    r = steady_state(flip, TR, TAU, Q, D, T1, t2)
    st = EPGState.equilibrium(r.n_orders)
    for _ in range(1500):
        _repeat(st, flip, D, t2)
    assert st.signal == pytest.approx(r.signal, abs=1e-10)


def test_the_orders_needed_are_chosen_stated_and_a_truncation_that_matters_is_refused():
    short = steady_state(10, TR, TAU, Q, 1.5e-10, T1, 19.8e-3)
    long_ = steady_state(10, TR, TAU, Q, 1.5e-10, T1, 600e-3)           # a long T2 needs more orders
    assert short.n_orders < long_.n_orders
    assert short.truncation <= short.tol and long_.truncation <= long_.tol
    with pytest.raises(ValueError, match="truncated"):
        steady_state(10, TR, TAU, Q, 1.5e-10, T1, 600e-3, n_orders=4)
    with pytest.raises(ValueError, match="truncated"):
        steady_state(10, TR, TAU, Q, 1.5e-10, T1, 600e-3, max_orders=16)
    stated = steady_state(10, TR, TAU, Q, 1.5e-10, T1, 600e-3, n_orders=long_.n_orders)
    assert stated.signal == pytest.approx(long_.signal, rel=1e-12)


def test_the_steady_state_against_free_molecules_where_buxton_is_off():
    """T2 60 ms, flip 10, D 0.15 um2/ms (Tendler 2020 table): the states give 0.013746 and Buxton's model
    0.014392. Molecules walked through 150 repetitions, the last 40 averaged, sit with the states."""
    flip, t2, D, n_rep = 10.0, 60e-3, 1.5e-10, 150
    walked = _walk(flip, TR, TAU, Q, D, T1, t2, np.zeros(n_rep), 150_000, seed=11)
    want = steady_state(flip, TR, TAU, Q, D, T1, t2).signal
    got = walked[-40:].mean()
    assert abs(got - want) < 3e-4
    assert abs(got - 0.014392) > 2 * abs(got - want)                # and not with Buxton's
    traj = _states(flip, TR, TAU, Q, D, T1, t2, np.zeros(n_rep))     # and the approach to it, period by period
    assert _rms(walked - traj) < 3e-4

