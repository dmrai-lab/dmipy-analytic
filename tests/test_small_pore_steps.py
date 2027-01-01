"""The loss of a pore that the water crosses many times within a step of the waveform: the Strang split of ``BlochTorrey1D`` and
``PermeableShell`` made it up to 25 times too large while the signal looked right to 1e-6 (dmrai-lab/dmipy-analytic).

The exact loss between plates is the second-order sum over the cosine modes, written out here on its own."""
import warnings

import numpy as np
import pytest

from dmipy_analytic import _strang
from dmipy_analytic.bloch_torrey import BlochTorrey1D
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.permeable_shell import PermeableShell, ShellSpec
from dmipy_analytic.restricted.matrix_method import MatrixPore

D, DT = 2e-9, 1e-4
PULSES = 0.1 * np.concatenate([np.ones(17), np.zeros(23), -np.ones(17)])


def _plates(width, g, dt):
    """``-ln S`` of water between plates ``width`` apart at second order in the gradient."""
    total = 0.0
    for n in range(1, 402, 2):
        rate = D * (np.pi * n / width) ** 2
        fade = -np.expm1(-rate * dt)
        past = mode = 0.0
        for a in g:
            mode += a * past * fade / rate + a * a * (dt - fade / rate) / rate
            past = past * (1.0 - fade) + a * fade / rate
        total += 8.0 * width ** 2 / (np.pi * n) ** 4 * mode
    return GAMMA ** 2 * total


@pytest.mark.parametrize("width,cells", [(0.2e-6, 60), (0.5e-6, 60), (1.3e-6, 60), (0.2e-6, 400)])
def test_the_loss_between_close_plates_is_exact(width, cells):
    signal = BlochTorrey1D([0.0, width], D, n_cells=cells).signal(PULSES, DT)
    assert -np.log(abs(signal)) == pytest.approx(_plates(width, PULSES, DT), rel=4e-3)


@pytest.mark.parametrize("geometry", ["slab", "cylinder", "sphere"])
@pytest.mark.parametrize("radius", [0.1e-6, 0.45e-6])
def test_the_loss_of_a_small_sealed_shell_is_that_of_the_matrix_method(geometry, radius):
    shell = PermeableShell(ShellSpec(geometry, radius, 2.0 * radius, D, D, 0.0), n_in=60, n_out=20,
                           n_harmonics=2 if geometry == "slab" else 6)
    got = shell.signal(PULSES, DT, start="intra")
    shape, size = {"slab": ("plane", 2.0 * radius)}.get(geometry, (geometry, 2.0 * radius))
    want = MatrixPore(shape, size, D).signal(PULSES, DT)
    assert abs(got.extra) < 1e-15
    assert 1.0 - abs(got.intra) == pytest.approx(1.0 - abs(want), rel=4e-3)


def test_too_few_parts_are_refused_with_the_number_it_takes():
    plates = BlochTorrey1D([0.0, 0.5e-6], D, n_cells=40)
    with pytest.raises(ValueError, match=r"^step_too_long: with sub_steps=1 .* 4\.0\d times .*sub_steps=128 "):
        plates.signal(PULSES, DT, sub_steps=1)
    loss = -np.log(abs(plates.signal(PULSES, DT, sub_steps=128)))
    assert loss == pytest.approx(_plates(0.5e-6, PULSES, DT), rel=2e-3)
    shell = PermeableShell(ShellSpec("cylinder", 0.1e-6, 0.2e-6, D, D, 1e-5), n_in=20, n_out=20, n_harmonics=4)
    with pytest.raises(ValueError, match=r"^step_too_long: with n_sub=2 "):
        shell.signal(PULSES, DT, n_sub=2, start="uniform")


def test_a_stated_number_is_played_as_stated_where_it_serves():
    plates = BlochTorrey1D([0.0, 4e-6], D, n_cells=40)
    one, two = (plates.signal(PULSES, DT, sub_steps=k) for k in (1, 2))
    assert 0.0 < abs(one - two) < 1e-4
    shell = PermeableShell(ShellSpec("sphere", 4e-6, 6e-6, D, D, 1e-5), n_in=20, n_out=20, n_harmonics=4)
    assert 0.0 < abs(shell.signal(PULSES, DT, n_sub=1, start="uniform").total
                     - shell.signal(PULSES, DT, n_sub=2, start="uniform").total) < 1e-4


def test_beyond_the_most_parts_it_refuses():
    """What the split refuses the exact steps answer: with the loss of the matrix method."""
    plates = BlochTorrey1D([0.0, 0.05e-6], D, n_cells=20)
    with pytest.raises(ValueError, match="^step_too_long: the loss does not stand still"):
        plates.settled_parts(PULSES[::4], 4 * DT)
    assert 1.0 - abs(plates.signal(PULSES[::4], 4 * DT)) == pytest.approx(_plates(0.05e-6, PULSES[::4], 4 * DT), rel=5e-3)


@pytest.mark.parametrize("parts", [1, 4, 64])
def test_the_forecast_is_the_split_that_is_played(parts):
    flips, played = {30}, np.abs(PULSES)[None]
    alone = BlochTorrey1D([0.0, 0.9e-6], D, n_cells=60)
    (lam, field), = alone._fields(played, flips)
    m = alone._play(played, DT, flips, parts).sum() / 0.9e-6
    fine = alone._play(played, DT, flips, 2048).sum() / 0.9e-6
    assert _strang.loss_ratio(lam, field, DT, parts)[0] == pytest.approx(np.log(abs(m)) / np.log(abs(fine)), rel=2e-3)


def test_the_step_squared_is_the_step_repeated(monkeypatch):
    layers = BlochTorrey1D([0.0, 1e-6, 2.5e-6], D, permeability=2e-5, R2=(5.0, 30.0), omega=(0.0, 50.0), n_cells=40)
    G = np.stack([PULSES, 0.3 * PULSES])
    squared = layers._play_squared(G, {40}, DT / 32, 5, 1.0)
    assert np.allclose(layers._play(G, DT, {40}, 32), squared, rtol=1e-10, atol=0.0)
    monkeypatch.setattr(BlochTorrey1D, "_play_squared", lambda *a: pytest.fail("the direct route was asked"))
    monkeypatch.setattr(np, "unique", lambda values: np.empty(10 ** 6))
    direct = layers._play(G, DT, {40}, 32)
    assert np.allclose(direct, squared, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("permeability,closed", [(0.0, 2), (3e-5, 1)])
def test_closed_compartments_keep_their_water_to_the_last_bit(permeability, closed):
    layers = BlochTorrey1D([0.0, 0.1e-6, 0.2e-6], D, permeability=permeability, density=(1.0, 0.0), n_cells=300)
    assert np.sum(layers.lam == 0.0) == closed
    left = layers.signal(np.zeros(200), 1e-3, by_layer=True)
    assert abs(left.sum() - 1.0) < 1e-11
    if permeability == 0.0:
        assert abs(left[1]) < 1e-11
    shell = PermeableShell(ShellSpec("sphere", 0.1e-6, 0.2e-6, D, D, permeability), n_in=150, n_out=150, n_harmonics=2)
    assert np.sum(shell.lam[0] == 0.0) == closed
    assert abs(shell.signal(np.zeros(200), 1e-3, start="intra").total - 1.0) < 1e-11


def test_walls_that_take_signal_keep_no_mode():
    layers = BlochTorrey1D([0.0, 1e-6, 2e-6], D, permeability=0.0, wall_relaxivity=(1e-5, 0.0), n_cells=40)
    assert np.sum(layers.lam == 0.0) == 0


def test_other_words_for_the_parts_are_refused():
    with pytest.raises(ValueError, match="positive integer or 'auto'"):
        BlochTorrey1D([0.0, 1e-6], D, n_cells=10).signal(PULSES, DT, sub_steps="fine")
    shell = PermeableShell(ShellSpec("sphere", 4e-6, 6e-6, D, D, 0.0), n_in=5, n_out=5, n_harmonics=2)
    with pytest.raises(ValueError, match="positive integer or 'auto'"):
        shell.signal(PULSES, DT, n_sub="fine", start="uniform")


@pytest.mark.parametrize("solver", ["plates", "sphere"])
def test_the_forecast_turns_the_field_at_a_180(solver):
    """Two pulses that touch, in a pore that remembers the first during the second: without the turn the loss is another."""
    g, flips = np.full(20, 0.02), {10}
    if solver == "plates":
        s = BlochTorrey1D([0.0, 3e-6], D, n_cells=60)
        (lam, field), = s._fields(g[None], flips)
        one, fine = (abs(s._play(g[None], DT, flips, m).sum() / 3e-6) for m in (1, 512))
    else:
        s = PermeableShell(ShellSpec("sphere", 1e-6, 2e-6, D, D, np.inf), n_in=40, n_out=40, n_harmonics=6)
        lam, field = s._field(g[None], flips)
        one, fine = (abs(s._play(g[None], DT, flips, "uniform", m).sum()) for m in (1, 256))
    turned = _strang.loss_ratio(lam, field, DT, 1)[0] - 1.0
    straight = _strang.loss_ratio(lam, np.abs(field) * np.sign(field[:, :, :1]), DT, 1)[0] - 1.0
    assert turned == pytest.approx(np.log(one) / np.log(fine) - 1.0, rel=0.03)
    assert abs(straight / turned - 1.0) > 0.1


def test_a_phase_of_all_the_water_is_no_loss():
    """The origin of the coordinate, under a waveform that does not balance, changes neither the refusal nor the parts."""
    g = np.abs(PULSES)
    near, far = (BlochTorrey1D([x, x + 0.5e-6], D, n_cells=40) for x in (0.0, 2e-4))
    for s in (near, far):
        (lam, field), = s._fields(g[None], set())
        assert _strang.parts_needed(lam, field, DT) == 128
        with pytest.raises(ValueError, match="^step_too_long: "):
            s.signal(g, DT, sub_steps=1)


def test_the_loss_is_judged_against_the_water_without_fields(monkeypatch):
    """One doubling beyond the forecast is enough, also where the walls take signal of their own."""
    played = []
    play = BlochTorrey1D._play
    monkeypatch.setattr(BlochTorrey1D, "_play", lambda self, *a, **k: (played.append((a[3], k.get("still", False))), play(self, *a, **k))[1])
    BlochTorrey1D([0.0, 3e-6], D, wall_relaxivity=1e-5, n_cells=40).settled_parts(PULSES, DT)
    assert played == [(1, True), (4, False), (8, False)]


def test_the_step_squared_turns_at_a_180_after_the_last_step():
    layers = BlochTorrey1D([0.0, 0.3e-6], D, omega=300.0, n_cells=20)
    end = len(PULSES)
    plain, turned = (layers._play_squared(PULSES[None], f, DT / 64, 6, 1.0) for f in (set(), {end}))
    assert np.max(np.abs(plain.imag)) > 0.1 * np.max(np.abs(plain))
    assert np.allclose(turned, np.conj(plain), rtol=1e-13, atol=0.0)


def test_the_jax_twin_takes_the_same_parts():
    """The twin asks the numpy model for the parts of a concrete waveform and refuses the same stated number; a traced waveform is
    played with the parts stated, or as it stands."""
    jax = pytest.importorskip("jax")
    from dmipy_analytic.jax.bloch_torrey import signal

    plates = BlochTorrey1D([0.0, 0.5e-6], D, n_cells=30)
    with jax.enable_x64(True):
        loss = 1.0 - abs(complex(signal(plates, PULSES, DT)))
        assert loss == pytest.approx(1.0 - abs(plates.signal(PULSES, DT)), rel=1e-4)
        assert loss == pytest.approx(_plates(0.5e-6, PULSES, DT), rel=2e-3)
        with pytest.raises(ValueError, match="^step_too_long: with sub_steps=1 "):
            signal(plates, PULSES, DT, sub_steps=1)
        def loss_of(k):
            return 1.0 - abs(complex(jax.jit(lambda g: signal(plates, g, DT, sub_steps=k))(PULSES)))

        with pytest.warns(UserWarning, match="^split_not_measured: .*settled_parts"):
            traced = [loss_of("auto")]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            traced += [loss_of(1), loss_of(plates.settled_parts(PULSES, DT))]
    assert traced[0] == traced[1] > 3.9 * loss
    assert traced[2] == pytest.approx(loss, rel=1e-3)
