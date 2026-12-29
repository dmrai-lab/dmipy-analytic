"""The closed ellipsoid against forms it shares nothing with: the eigenmodes of the sphere from any side, the tubes of a
long cigar's sections, the form factor of the pore under two sharp pulses far apart, free diffusion less the surface at
short times, and what must hold for any pore."""
import numpy as np
import pytest

pytest.importorskip("scipy.special")

from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.ellipsoid import DegreeNotSettled, EllipsoidPore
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
    monkeypatch.setattr(EllipsoidPore, "_at", lambda self, degree, pieces: next(values))
    result = EllipsoidPore([1e-6] * 3, D).signal([(1, 0, 0)], .001)
    assert (result.value, result.degree) == (.3, 14)
