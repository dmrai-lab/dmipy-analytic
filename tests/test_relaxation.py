"""The two-region exchange relations and the two-pool Bloch-McConnell forms: the conversions invert each other, the
free pool's transverse decay is ``R2 + k_f`` when the bound pool is invisible and plain ``T2`` without exchange, the
longitudinal exchange reaches its equilibrium and transfers a saturation, and the Z-spectrum has the MT dip."""
import numpy as np
import pytest

pytest.importorskip("scipy.linalg")                             # the matrix exponential's extra

from dmipy_analytic import relaxation as mt


def test_kappa_forward_rate_roundtrip():
    S_over_V = 2.0 / 5e-6            # cylinder S/V = 2/R, R = 5 um
    kappa_MT = 3e-6
    k_f = mt.forward_rate(kappa_MT, S_over_V)
    assert mt.kappa_MT_from_forward_rate(k_f, S_over_V) == pytest.approx(kappa_MT)


def test_bound_fraction_and_dwell_roundtrip():
    S_over_V = 4e5
    kappa_MT, dwell = 2e-6, 5e-3
    k_f = mt.forward_rate(kappa_MT, S_over_V)
    f_b = mt.bound_fraction(kappa_MT, dwell, S_over_V)
    # invert: dwell_time_from_fraction(f_b, k_f) must recover dwell
    assert mt.dwell_time_from_fraction(f_b, k_f) == pytest.approx(dwell, rel=1e-9)
    # sanity: f_b in (0,1)
    assert 0.0 < f_b < 1.0


def test_transverse_reduces_to_R2_plus_kf():
    T2a, k_f, k_r = 0.080, 30.0, 100.0
    t = np.linspace(0, 0.05, 40)
    # very short bound T2 -> bound transverse vanishes instantly -> pure -(R2a+kf)t
    S = mt.bloch_mcconnell_transverse(t, T2a=T2a, T2b=1e-8, k_f=k_f, k_r=k_r,
                                      T1a=1.0, T1b=1.0)
    expected = np.exp(-(1.0 / T2a + k_f) * t)
    # allow a little slack at t=0 region; compare the decay rate via log-fit
    slope = np.polyfit(t, np.log(S), 1)[0]
    assert slope == pytest.approx(-(1.0 / T2a + k_f), rel=2e-3)
    assert np.allclose(S, expected, atol=5e-3)


def test_transverse_no_exchange_is_plain_T2():
    T2a = 0.06
    t = np.linspace(0, 0.05, 25)
    S = mt.bloch_mcconnell_transverse(t, T2a=T2a, T2b=1e-3, k_f=0.0, k_r=1.0,
                                      M0b=0.0)
    assert np.allclose(S, np.exp(-t / T2a), atol=1e-6)


def test_longitudinal_exchange_reaches_equilibrium():
    T1a, T1b = 1.0, 1.0
    k_f, k_r = 40.0, 120.0
    M0a = 1.0
    # invert both pools, evolve >> T1 -> should recover to +M0
    Mza = mt.bloch_mcconnell_longitudinal(10.0, T1a=T1a, T1b=T1b, k_f=k_f, k_r=k_r,
                                          M0a=M0a)
    assert Mza == pytest.approx(M0a, rel=1e-3)


def test_longitudinal_saturation_transfer():
    # Saturate the bound pool (Mzb0=0), free pool intact; exchange should pull the
    # free pool down transiently (bound acts as a sink), then both recover.
    T1a, T1b = 1.2, 1.0
    k_f, k_r = 50.0, 150.0
    M0a = 1.0
    early = mt.bloch_mcconnell_longitudinal(
        0.002, T1a=T1a, T1b=T1b, k_f=k_f, k_r=k_r, M0a=M0a,
        Mza0=M0a, Mzb0=0.0)
    assert early < M0a               # free pool dips due to transfer to saturated bound


def test_z_spectrum_shape():
    offs = np.array([-30000.0, -5000.0, -1000.0, 0.0, 1000.0, 5000.0, 30000.0])
    Z = mt.mt_z_spectrum(offs, w1_hz=200.0, t_sat=0.5, T1a=1.0, T2a=0.08,
                         T1b=1.0, T2b=1e-5, k_f=40.0, k_r=120.0)
    # deepest saturation at 0 Hz (direct + MT), recovers far off-resonance
    assert Z[3] == min(Z)
    assert Z[0] > Z[3] and Z[-1] > Z[3]
    # broad bound saturation: far-offset Z is still < full recovery (some MT dip)
    assert Z[0] < 1.0


def test_spin_lock_on_resonance_is_R2():
    assert mt.spin_lock_rate(1.3, 14.0, offset_hz=0.0, w1_hz=400.0) == 14.0


def test_spin_lock_far_off_resonance_approaches_R1():
    rates = mt.spin_lock_rate(1.3, 14.0, offset_hz=[-4e8, 4e8], w1_hz=400.0)
    np.testing.assert_allclose(rates, [1.3, 1.3], atol=2e-11, rtol=0.0)


def test_spin_lock_without_rf_at_nonzero_offset_is_R1():
    assert mt.spin_lock_rate(1.3, 14.0, offset_hz=-400.0, w1_hz=0.0) == 1.3


def test_spin_lock_rejects_undefined_effective_field():
    with pytest.raises(ValueError, match="effective field"):
        mt.spin_lock_rate(1.3, 14.0, offset_hz=0.0, w1_hz=0.0)


@pytest.mark.parametrize("offset_hz", [-350.0, 350.0])
def test_spin_lock_matches_projected_bloch_evolution(offset_hz):
    R1, R2, w1_hz = 1.3, 14.0, 640.0
    generator = mt.two_pool_generator(
        R1a=R1, R2a=R2, R1b=R1, R2b=R2, k_f=0.0, k_r=0.0,
        M0a=0.0, M0b=0.0, dw_a=2.0 * np.pi * offset_hz, w1=2.0 * np.pi * w1_hz,
    )
    # Evolve a deviation from the driven steady state, where the affine recovery cancels.
    direction = np.array([w1_hz, 0.0, offset_hz])
    direction /= np.linalg.norm(direction)
    initial = np.zeros(7)
    initial[:3] = direction
    times = np.linspace(0.0, 0.15, 41)
    projected = [direction @ mt.evolve_two_pool(initial, t, generator)[:3] for t in times]
    rate = mt.spin_lock_rate(R1, R2, offset_hz=offset_hz, w1_hz=w1_hz)
    # Strong-lock regime: finite-field coupling to the transverse modes is small.
    np.testing.assert_allclose(projected, np.exp(-rate * times), rtol=1e-5, atol=0.0)
