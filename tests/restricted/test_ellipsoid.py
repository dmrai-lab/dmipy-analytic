"""The closed ellipsoid against forms it shares nothing with: the eigenmodes of the sphere from any side, the tubes of a
long cigar's sections, the form factor of the pore under two sharp pulses far apart, free diffusion less the surface at
short times, and what must hold for any pore."""
import numpy as np
import pytest

pytest.importorskip("scipy.special")

from dmipy_analytic import _modal_steps
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.ellipsoid import DegreeNotSettled, EllipsoidPore, _unit_ball
from dmipy_analytic.restricted.matrix_method import MatrixPore

D = 2e-9


def _pair(vector, delta, gap):
    g = np.asarray(vector, float)
    return np.stack([g, 0 * g, -g]), [delta, gap, delta]


@pytest.mark.parametrize("strength", [.5, 1.5, 3.])
def test_equal_axes_are_the_sphere_from_any_side(strength):
    radius, delta = 4e-6, .002
    sphere = MatrixPore("sphere", 2 * radius, D, n_modes=(12, 12)).signal([strength, 0., -strength], delta)
    side = np.array([.48, -.6, .64])
    result = EllipsoidPore([radius] * 3, D).signal(*_pair(strength * side, delta, delta), tolerance=1e-7)
    assert .001 < abs(sphere) < .95
    assert abs(result.value - sphere) < 2e-6


def test_a_long_cigar_across_is_the_tubes_of_its_sections():
    """Not ONE cylinder: the section shrinks along the axis, r(z)^2 = R^2 (1 - z^2 / c^2), and each weighs by its area."""
    radius, strength, delta = 4e-6, 1.5, .002
    z, w = np.polynomial.legendre.leggauss(16)
    share = np.sqrt(1 - z**2)
    tubes = [MatrixPore("cylinder", 2 * radius * s, D, n_modes=(10, 10)).signal([strength, 0., -strength], delta) for s in share]
    sections = np.sum(w * share**2 * tubes) / np.sum(w * share**2)
    result = EllipsoidPore([radius, radius, 100 * radius], D).signal(*_pair((strength, 0, 0), delta, delta))
    assert abs(result.value - sections) < 1e-4
    assert abs(result.value - tubes[8]) > .01                         # the widest tube alone is another number


def test_two_sharp_pulses_far_apart_give_the_form_factor_of_the_pore():
    """|3 (sin s - s cos s) / s^3|^2 with s^2 = sum (q_c a_c)^2: the diffraction pattern of a ball, stretched."""
    axes, q = np.array([1.5e-6, 2.5e-6, 4e-6]), np.array([9e5, -6e5, 5e5])
    s = np.linalg.norm(q * axes)
    form = 3 * (np.sin(s) - s * np.cos(s)) / s**3
    delta = 1e-9
    result = EllipsoidPore(axes, D).signal(*_pair(q / GAMMA / delta, delta, .2), tolerance=1e-7)
    assert form**2 < .5 and abs(result.value - form**2) < 1e-5


def test_the_start_of_the_loss_is_free_water_less_the_surface():
    """Two sharp pulses a short time t apart: the mean square step along x is 2 D t (1 - (4 / 3 sqrt(pi)) (S_x / V) sqrt(D t)),
    S_x the integral of n_x^2 over the surface (Mitra, Sen & Schwartz 1993, Phys. Rev. B 47:8565, per direction)."""
    axes, t, q = np.array([3e-6, 3e-6, 9e-6]), 2e-5, 2e5
    c, w = np.polynomial.legendre.leggauss(400)
    a, b = axes[0], axes[2]
    normal = np.sqrt((1 - c**2) / a**2 + c**2 / b**2)                 # dS = a a b |(u_x / a, u_y / a, u_z / b)| dOmega
    across = 2 * np.pi * np.sum(w * a * a * b * (1 - c**2) / 2 / a**2 / normal)
    volume = 4 / 3 * np.pi * a * a * b
    signal = EllipsoidPore(axes, D).signal(*_pair((q / GAMMA / 1e-10, 0, 0), 1e-10, t), tolerance=1e-7).value.real
    slowed = 1 + np.log(signal) / (q**2 * D * t)
    assert slowed == pytest.approx(4 / (3 * np.sqrt(np.pi)) * across / volume * np.sqrt(D * t), rel=.1)


def test_no_gradient_loses_nothing_and_a_waveform_played_backwards_or_upside_down_reads_the_same():
    pore = EllipsoidPore([2e-6, 3e-6, 7e-6], D)
    assert pore.signal(np.zeros((5, 3)), .01).value == pytest.approx(1, abs=1e-13)
    g, dt = 3 * np.array([[.2, .1, -.05], [-.1, .3, .1], [.05, -.2, .02], [-.1, .1, -.1]]), .002
    plain = pore.signal(g, dt).value
    assert abs(plain) < .9
    assert plain == pytest.approx(pore.signal(g[::-1], dt).value, abs=1e-10)
    assert plain == pytest.approx(pore.signal(-g, dt).value, abs=1e-10)


def test_axes_and_gradient_turned_round_together_read_the_same():
    axes, g, dt = np.array([1.5e-6, 2.5e-6, 4e-6]), 3 * np.array([[.4, -.3, .2], [-.1, .2, -.4], [-.3, .1, .2]]), [.003, .001, .002]
    one = EllipsoidPore(axes, D).signal(g, dt).value
    order = [2, 0, 1]
    assert abs(one) < .9
    assert one == pytest.approx(EllipsoidPore(axes[order], D).signal(g[:, order], dt).value, abs=1e-5)


def test_equal_steps_in_a_row_are_one_step():
    pore, g = EllipsoidPore([2e-6, 3e-6, 4e-6], D), np.array([.5, -.2, .3])
    fine = pore.signal(np.repeat([g, 0 * g, -g], [4, 2, 4], axis=0), 5e-4)
    assert fine == pore.signal([g, 0 * g, -g], [2e-3, 1e-3, 2e-3])


def test_what_does_not_settle_and_wrong_input_are_refused_by_name(monkeypatch):
    monkeypatch.setattr("dmipy_analytic.restricted.ellipsoid.DEGREES", (4, 6, 8))
    pore = EllipsoidPore([4e-6, 5e-6, 3e-5], D)
    with pytest.raises(DegreeNotSettled, match="degree 8"):
        pore.signal(*_pair((0, 0, 4.), .002, .001))
    for g, dt in (([(1, 0, 0)], 0.), ([(1, 0)], .001), (np.empty((0, 3)), .001), ([(1, 0, 0)], [.1, .1]), ([(np.nan, 0, 0)], .1)):
        with pytest.raises(ValueError):
            pore.signal(g, dt)
    with pytest.raises(ValueError, match="tolerance"):
        pore.signal([(1, 0, 0)], .001, tolerance=0)
    with pytest.raises(ValueError, match="half_axes"):
        EllipsoidPore([1e-6, 0., 1e-6], D)
    with pytest.raises(ValueError, match="D must"):
        EllipsoidPore([1e-6] * 3, -D)


def test_one_small_change_is_not_enough_to_settle(monkeypatch):
    """Two degrees can agree by chance while the signal still moves: two small changes in a row are asked for."""
    values = iter([.9, .5, .5, .3, .3, .3])
    monkeypatch.setattr(EllipsoidPore, "_along", lambda self, degree, *waveform: np.array([next(values)]))
    result = EllipsoidPore([1e-6] * 3, D).signal([(1, 0, 0)], .001)
    assert (result.value, result.degree) == (.3, 14)


def _curve(n=67, turns=1.7):
    return np.cos(2 * np.pi * turns * (np.arange(n) + .5) / n)


def test_waveforms_of_one_call_are_the_waveforms_alone():
    """Strengths along two directions, one played backwards in sign, one without a gradient and one that turns."""
    pore = EllipsoidPore([2.7e-6, 4.3e-6, 7.9e-6], D)
    one, other = np.array([.48, -.6, .64]), np.array([0., .8, .6])
    wave, dt = _curve(), 2.3e-4
    turning = np.stack([.11 * wave, 0 * wave, .07 * _curve(turns=.6)], axis=1)
    g = np.stack([.19 * np.outer(wave, one), .031 * np.outer(wave, other), -.19 * np.outer(wave, one), 0 * turning, turning,
                  .29 * np.outer(wave, one)])
    got = pore.signal(g, dt)
    assert got.value.shape == got.degree.shape == got.change.shape == (6,)
    for k, row in enumerate(g):
        alone = pore.signal(row, dt)
        assert isinstance(alone.value, complex) and isinstance(alone.degree, int)
        assert got.value[k] == pytest.approx(alone.value, rel=0, abs=1e-12)
        assert got.degree[k] == alone.degree and got.change[k] <= 1e-5
    assert abs(got.value[3] - 1.) < 1e-13 and abs(got.value[0] - got.value[2]) < 1e-12 and got.value[5].real < got.value[0].real < .99


def test_every_step_is_the_whole_exponential():
    """The real steps, shared by a table or not, against the complex exponential of the same polynomials, step by step."""
    from scipy.linalg import expm

    pore = EllipsoidPore([2.7e-6, 4.3e-6, 7.9e-6], D)
    u, wave = np.array([.48, -.6, .64]), _curve()
    stiffness, place, start, odd = _unit_ball(6)
    diffusion = sum(D / a**2 * k for a, k in zip(pore.half_axes, stiffness))
    position = sum(c * a * x for c, a, x in zip(u, pore.half_axes, place))
    strong = 1900. * _curve(turns=2.)                                                                 # 6 rad within a step of 2 us
    for amplitudes, dt in ((.19 * wave, 2.3e-4), (.23 * np.sign(wave), 2.3e-4), (strong, 2e-6)):
        state = start.astype(complex)
        for g in amplitudes:
            state = expm(-dt * (diffusion + 1j * GAMMA * g * position)) @ state
        got = pore._along(6, u, amplitudes[None], [dt] * len(wave))[0]
        assert abs(got) > .05
        assert got == pytest.approx((start @ state).real, rel=0, abs=1e-12)
        turned = pore._turning(6, np.outer(amplitudes, u), [dt] * len(wave))
        assert turned == pytest.approx(got, rel=0, abs=1e-11)
    assert odd.sum() == 3 + 10 + 21 and abs(position[np.ix_(odd, odd)]).max() < 1e-12 * abs(position).max()      # degrees 1, 3 and 5


def test_strengths_along_one_direction_share_their_exponentials(monkeypatch):
    made, real = [], _modal_steps.expm1
    monkeypatch.setattr(_modal_steps, "expm1", lambda A: made.append(A.shape) or real(A))
    pore, u = EllipsoidPore([3e-6, 3e-6, 5e-6], D), np.array([.6, 0., .8])
    counts = []
    for strengths in ([.3], np.linspace(.006, .3, 50)):
        made.clear()
        pore.signal(np.array(strengths)[:, None, None] * np.outer(_curve(), u), 2.3e-4)
        counts.append(list(made))
    assert counts[0] == counts[1] and all(shape[0] <= 24 for shape in counts[0])


def test_a_gradient_that_turns_a_little_is_not_read_as_one_that_does_not():
    """The second pulse lies 60 degrees from the first. Along the line of the stronger alone the signal would be another."""
    pore, first, second = EllipsoidPore([2.7e-6, 4.3e-6, 7.9e-6], D), np.array([.3, 0., 0.]), np.array([.14, .2425, 0.])
    g, dt = np.stack([first, 0 * first, -first, second, 0 * first, -second]), [2e-3, 3e-3, 2e-3, 2e-3, 3e-3, 2e-3]
    both = pore.signal(g, dt).value.real
    flat = pore.signal(np.outer(g @ [1., 0., 0.], [1., 0., 0.]), dt).value.real
    assert flat - both > 1e-2
    for degree in (8, 10):
        assert pore._turning(degree, g, dt) == pytest.approx(both, rel=0, abs=1e-5)


def test_steps_of_unequal_length_are_as_long_as_they_say():
    """Steps in a row that hold one gradient are one run of the sum of their lengths."""
    pore, u = EllipsoidPore([2.7e-6, 4.3e-6, 7.9e-6], D), np.array([.48, -.6, .64])
    cut = pore.signal(np.outer([.3, .3, 0., -.3, -.3, -.3], u), [1.3e-3, .4e-3, 5e-3, .2e-3, .9e-3, .6e-3]).value
    whole = pore.signal(np.outer([.3, 0., -.3], u), [1.7e-3, 5e-3, 1.7e-3]).value
    assert cut == pytest.approx(whole, rel=0, abs=1e-13) and cut.real < .95


def test_a_signal_is_read_at_the_degree_where_it_stood_still(monkeypatch):
    """A weak waveform asked beside a strong one settles first, and keeps its own degree, value and change."""
    weak, strong = iter([.9, .5, .5, .5, .8, .8]), iter([.9, .5, .4, .3, .3, .3])
    monkeypatch.setattr(EllipsoidPore, "_along", lambda self, degree, *waveform: np.array([next(weak), next(strong)]))
    got = EllipsoidPore([1e-6] * 3, D).signal([[(1, 0, 0)], [(2, 0, 0)]], .001)
    assert got.value.tolist() == [.5, .3] and got.degree.tolist() == [10, 14] and got.change.tolist() == [0., 0.]
