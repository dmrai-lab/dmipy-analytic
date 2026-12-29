"""Concentric leaking layers against routes they share nothing with: finite volumes on the radius written for this test,
the two-layer finite volumes of ``permeable_shell``, the eigenmodes of the plain and the hollow pore, and what must hold
for any pore: conservation, equal density at equilibrium, turning."""
import numpy as np
import pytest

pytest.importorskip("scipy.special")

from scipy import sparse
from scipy.sparse.linalg import splu

from dmipy_analytic.constants import GAMMA
from dmipy_analytic.nested_walls import (ModalConvergenceError, NestedWalls, SpectralCountMismatch,
                                         SpectralCountUnresolved)
from dmipy_analytic.permeable_shell import PermeableShell, ShellSpec, pgse_waveform
from dmipy_analytic.restricted.matrix_method import AnnulusPore, MatrixPore


def _pgse(b, delta, separation, dimension=2):
    """``b`` in s/mm^2; the gradient along the first axis."""
    strength = np.sqrt(b * 1e6 / (separation - delta / 3)) / (GAMMA * delta)
    vector = np.eye(dimension)[0] * strength
    wait = [(separation - delta, np.zeros_like(vector))] if separation > delta else []
    return [(delta, vector), *wait, (delta, -vector)]


def _finite_volumes(dimension, layers, leaks, density, waveform, reads, cells, harmonics, step):
    """The share of the starting water in every layer at each read, in um and ms: volumes on the radius, harmonics of the
    angle to the gradient, an L-stable step of second order. ``layers`` (radius, D, T2), ``waveform`` (ms, T/m)."""
    radii, diffusivity, t2 = (np.array(x, float) for x in zip(*layers))
    inner = np.r_[0, radii[:-1]]
    counts = np.rint(cells * (radii - inner) / radii[-1]).astype(int)
    edges = np.concatenate([np.linspace(a, b, n + 1)[:-1] for a, b, n in zip(inner, radii, counts)] + [radii[-1:]])
    layer = np.repeat(np.arange(len(radii)), counts)
    width, d, volume = np.diff(edges), diffusivity[layer], np.diff(edges**dimension) / dimension
    resistance = width[:-1] / 2 / d[:-1] + width[1:] / 2 / d[1:]
    for wall, leak in zip(np.cumsum(counts)[:-1], leaks):
        resistance[wall - 1] += 1 / leak
    flow = edges[1:-1]**(dimension - 1) / resistance
    spread = sparse.diags([-np.r_[flow, 0] - np.r_[0, flow], flow, flow], [0, 1, -1])
    spread = sparse.diags(1 / volume) @ spread
    if dimension == 2:                                                  # the mean of 1 / r^2 over each volume
        turning = np.r_[4 / edges[1]**2, np.log(edges[2:] / edges[1:-1]) / volume[1:]]
    else:
        turning = width / volume
    place = np.diff(edges**(dimension + 1)) / (dimension + 1) / volume  # the mean of r over each volume
    order = np.arange(harmonics + 1)
    if dimension == 2:                                                  # x = r cos(phi) on cos(k phi)
        up, down = np.r_[1., np.full(harmonics - 1, .5)], np.full(harmonics, .5)
    else:                                                               # x = r cos(theta) on P_l(cos theta)
        up, down = (order[:-1] + 1) / (2 * order[:-1] + 1), order[1:] / (2 * order[1:] + 1)
    along = sparse.kron(sparse.diags([up, down], [-1, 1]), sparse.diags(place), format="csc")
    loss = sparse.block_diag([spread - sparse.diags(d * k * (k + dimension - 2) * turning + 1 / t2[layer]) for k in order], format="csc")
    state = np.zeros(loss.shape[0], complex)
    state[:len(layer)] = np.array(density, float)[layer]
    start = (state[:len(layer)].real * volume).sum()
    one, share = sparse.identity(len(state), format="csc"), 1 - np.sqrt(.5)
    ends, time, out = np.cumsum([duration for duration, _ in waveform]), 0., []
    for stop in sorted({*ends.tolist(), *reads}):
        gradient = waveform[int(np.searchsorted(ends, time + 1e-9))][1]
        steps = int(np.ceil((stop - time) / step - 1e-9))
        h = (stop - time) / steps
        rate = loss - 1j * GAMMA * 1e-9 * gradient * along
        solver = splu((one - share * h * rate).tocsc())
        for _ in range(steps):
            first = solver.solve(rate @ state)
            second = solver.solve(rate @ (state + (1 - share) * h * first))
            state = state + h * ((1 - share) * first + share * second)
        time = stop
        if stop in reads:
            out.append(np.bincount(layer, (state[:len(layer)] * volume).real)
                       + 1j * np.bincount(layer, (state[:len(layer)] * volume).imag))
    return np.array(out) / start


CASES = [  # layers (radius um, D um^2/ms, T2 ms), leaks (um/ms), densities at the start, the strength in T/m
    (2, [(3., 1.1, 60.), (4.5, 2.9, 20.), (6., .6, 70.)], (.02, .06), (1., 0., .3), .9),
    (3, [(3., 2.2, 50.), (5., .5, np.inf), (8., 1.7, 12.)], (.02, .003), (0., 1., 0.), 1.1),
]


@pytest.mark.parametrize("dimension, layers, leaks, density, strength", CASES, ids=["cylinder", "sphere"])
def test_three_layers_against_finite_volumes(dimension, layers, leaks, density, strength):
    waveform = [(3., strength), (4., 0.), (2., -1.5 * strength), (5., .02)]
    reads = [1., 3., 9., 14.]
    coarse, fine = (_finite_volumes(dimension, layers, leaks, density, waveform, reads, cells, 14, step)
                    for cells, step in ((70, .04), (140, .02)))
    expected = fine + (fine - coarse) / 3                               # both errors fall with the square
    pore = NestedWalls("cylinder" if dimension == 2 else "sphere",
                       [(r * 1e-6, d * 1e-9, None if np.isinf(t) else t * 1e-3) for r, d, t in layers], [*(k * 1e-3 for k in leaks), 0.])
    along = np.eye(dimension)[0]
    result = pore.signal([(t * 1e-3, g * along) for t, g in waveform], np.array(reads) * 1e-3, density, tolerance=3e-5)
    assert abs(result.total[-1]) < .7
    np.testing.assert_allclose(result.layers, expected, atol=5e-5, rtol=0.)
    np.testing.assert_allclose(result.total, result.layers.sum(axis=1), atol=1e-14)


def test_one_wall_is_the_permeable_shell():
    delta, separation, dt, d_in, d_out, leak = .006, .018, .0005, 1.5e-9, 2.4e-9, 4e-5
    shell = PermeableShell(ShellSpec("cylinder", 5e-6, 10e-6, d_in, d_out, leak), n_in=100, n_out=100, n_harmonics=8)
    pore = NestedWalls("cylinder", [(5e-6, d_in, None), (10e-6, d_out, None)], [leak, 0.])
    waveform = _pgse(1500., delta, separation)
    played, flip = pgse_waveform(waveform[0][1][0], delta, separation, dt)
    expected = shell.signal(played, dt, start="intra", n_sub=12, refocus=flip)
    result = pore.signal(waveform, [delta + separation], [1., 0.], tolerance=1.1e-5)
    assert max(abs(result.layers[0] - [expected.intra, expected.extra])) < 1.5e-5
    assert abs(expected.extra) > .02


@pytest.mark.parametrize("geometry, dimension", [("cylinder", 2), ("sphere", 3)])
def test_equal_layers_without_walls_are_the_plain_pore(geometry, dimension):
    d, radius = 2e-9, 8e-6
    pore = NestedWalls(geometry, [(4e-6, d, None), (6e-6, d, None), (radius, d, None)], [np.inf, np.inf, 0.])
    waveform = _pgse(1800., .008, .016, dimension)
    g = waveform[0][1][0]
    expected = MatrixPore(geometry, 2 * radius, d, n_modes=(10, 10)).signal([g, 0., -g], .008)
    assert abs(pore.signal(waveform, [.024], [1., 1., 1.], tolerance=1.1e-5).total[0] - expected) < 2e-6


def test_sealed_layers_keep_their_own_water():
    radii, d = [4e-6, 6e-6, 8e-6], 2e-9
    pore = NestedWalls("cylinder", [(r, d, None) for r in radii], [0., 0., 0.])
    waveform = _pgse(2100., .008, .016)
    g = waveform[0][1][0]
    alone = [MatrixPore("cylinder", 2 * radii[0], d, n_modes=(9, 8)),
             AnnulusPore(2 * radii[1], 2 * radii[0], d, n_modes=(9, 8)), AnnulusPore(2 * radii[2], 2 * radii[1], d, n_modes=(9, 8))]
    for layer, density in enumerate(np.eye(3)):
        result = pore.signal(waveform, [.024], density, tolerance=1.1e-5)
        assert abs(result.layers[0, layer] - alone[layer].signal([g, 0., -g], .008)) < 2e-6
        np.testing.assert_array_equal(result.layers[0, density == 0.], 0.)


@pytest.mark.parametrize("geometry, dimension", [("cylinder", 2), ("sphere", 3)])
def test_without_a_gradient_water_is_kept_and_ends_at_one_density(geometry, dimension):
    radii = np.array([2e-6, 5e-6, 6e-6])
    layers = [(radii[0], 2e-9, None), (radii[1], .5e-9, None), (radii[2], 3e-9, None)]
    still = np.zeros(dimension)
    pore = NestedWalls(geometry, layers, [2e-5, 1e-5, 0.])
    result = pore.signal([(5., still)], [.001, .02, 5.], [1., 0., 0.], tolerance=1e-5)
    np.testing.assert_allclose(result.total, 1., atol=1e-12)
    volume = np.diff(np.r_[0., radii]**dimension)
    assert abs(result.layers[0, 0]) > .8
    np.testing.assert_allclose(result.layers[-1], volume / volume.sum(), atol=1e-9)
    fading = NestedWalls(geometry, [(r, d, .03) for r, d, _ in layers], [2e-5, 1e-5, 0.])  # one T2 for all: a common factor
    faded = fading.signal([(5., still)], [.001, .02], [1., 0., 0.], tolerance=1e-5)
    np.testing.assert_allclose(faded.layers, result.layers[:2] * np.exp(-np.array([[.001], [.02]]) / .03), atol=1e-7)


def test_two_rates_that_nearly_touch_are_both_found_and_a_missing_one_is_refused():
    """Two sealed pores, D chosen so that their rates agree, joined by a wall that lets almost nothing through: the rates
    differ by 7e-5 in 1200 /s, and the matching condition has the same sign on both sides of the pair."""
    pore = NestedWalls("cylinder", [(5e-6, 2e-9, None), (10e-6, 2.873714579e-9, None)], [1e-10, 0.])
    block, scale = pore._blocks[0][1], pore.time_scale * 1e3
    lo, hi = np.array([1.17445765137, 1.17465765137]) * scale
    assert block.matching(0, lo) * block.matching(0, hi) > 0.
    assert (block.count(0, lo), block.count(0, hi)) == (2, 4)
    roots = block.roots(0, lo, hi, 2, 4)
    np.testing.assert_allclose(np.asarray(roots) / scale, [1.174557651370, 1.174557729468], rtol=0., atol=2e-10)
    brackets = block.brackets(0, lo, hi, 2, 4)
    with pytest.raises(SpectralCountMismatch, match="counted 2, returned 1"):
        block.check_roots(0, hi, brackets, roots[:1], 2)
    with pytest.raises(SpectralCountMismatch, match="counted 2, returned 2"):
        block.check_roots(0, hi, brackets, roots[:1] * 2, 2)


def test_a_turned_program_in_two_directions_reads_the_same():
    pore = NestedWalls("sphere", [(3e-6, 2.2e-9, .05), (5e-6, .5e-9, None), (8e-6, 1.7e-9, .012)], [2e-5, 3e-6, 0.])
    program = [(.003, (.5, 0., 0.)), (.002, (0., 0., 0.)), (.003, (-.3, .4, 0.))]
    a, b = np.deg2rad((37., 71.))
    turn = (np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
            @ np.array([[np.cos(b), 0., np.sin(b)], [0., 1., 0.], [-np.sin(b), 0., np.cos(b)]]))
    plain = pore.signal(program, [.008], [0., 1., 0.], tolerance=1e-4)
    turned = pore.signal([(d, turn @ np.array(g)) for d, g in program], [.008], [0., 1., 0.], tolerance=1e-4)
    assert abs(plain.total[0]) < .8
    np.testing.assert_allclose(turned.layers, plain.layers, atol=1e-9, rtol=0.)


def test_a_waveform_given_as_a_function_reads_as_its_segments():
    pore = NestedWalls("cylinder", [(4e-6, 2e-9, .04), (8e-6, 1e-9, None)], [2e-5, 0.])
    vector = np.array([.35, -.2])
    segments = pore.signal([(.006, vector)], [.002, .006], [1., 0.], tolerance=1e-4)
    function = pore.signal(lambda time: vector, [.002, .006], [1., 0.], tolerance=1e-4)
    assert abs(segments.total[1]) < .8
    np.testing.assert_allclose(function.layers, segments.layers, atol=1e-6, rtol=0.)


def test_what_does_not_settle_is_refused_by_name(monkeypatch):
    pore = NestedWalls("cylinder", [(4e-6, 2e-9, .02), (8e-6, 1e-9, None)], [2e-5, 0.])
    read, program = NestedWalls._read, [(.006, (0., 0.))]

    def drifting(self, *args, split=False):
        values, tail, count = read(self, *args, split=split)
        return values + (2e-4 if split else 0.), tail, count

    pore.signal(program, [.006], [1., 1.], tolerance=1e-4)
    monkeypatch.setattr(NestedWalls, "_read", drifting)
    with pytest.raises(ModalConvergenceError, match="unresolved"):
        pore.signal(program, [.006], [1., 1.], tolerance=1e-4)
    block = pore._blocks[0][1]
    monkeypatch.setattr(type(block), "phase", lambda self, degree, rate, tolerance: np.pi + 2e-11 + tolerance * 10)
    pore._counts.clear()
    with pytest.raises(SpectralCountUnresolved, match=r"degree 0, block 0, cutoff .*counts \(2, 2\)"):
        pore._cutoff(0, 16.)


def test_wrong_input_is_refused_by_name():
    two = [(4e-6, 2e-9, None), (8e-6, 2e-9, None)]
    for geometry, layers, leaks, message in (
            ("cube", two, [0., 0.], "geometry"), ("sphere", [], [], "at least one layer"),
            ("sphere", two, [1e-5], "wall 1"), ("sphere", two, [1e-5, 1e-5], "exterior wall"),
            ("sphere", two[::-1], [1e-5, 0.], "layer 1 radius must strictly increase"),
            ("sphere", two, [-1e-5, 0.], "wall 0 permeability"), ("sphere", [(4e-6, 0., None)], [0.], "layer 0 D"),
            ("sphere", [(4e-6, 2e-9, -1.)], [0.], "layer 0 T2"), ("sphere", [(4e-6, 2e-9)], [0.], "layer 0 needs")):
        with pytest.raises(ValueError, match=message):
            NestedWalls(geometry, layers, leaks)
    pore, pulse = NestedWalls("cylinder", two, [np.inf, 0.]), [(.002, (.1, 0.))]
    for waveform, reads, density, message in (
            ([(.001, (0., 0., .1))], [.001], [1., 1.], "axial gradient"), (pulse, [.003], [1., 1.], "cover every read"),
            (pulse, [.002, .001], [1., 1.], "read_times"), (pulse, [.002], [1.], "one initial weight per layer"),
            (pulse, [.002], [1., -1.], "layer 1 initial weight"), (pulse, [.002], [0., 0.], "at least one layer")):
        with pytest.raises(ValueError, match=message):
            pore.signal(waveform, reads, density, tolerance=1e-4)
