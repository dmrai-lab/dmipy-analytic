"""The 2-D Bloch-Torrey solver on a periodic cell with circular walls, against what is known exactly:

* free water (closed form for any waveform of constant pieces, finite and instantaneous);
* the closed cylinder, inside water, finite pulses (the matrix method of the package): the error falls about fourfold for
  every halving of the tiles AND of the step, and for the step alone;
* the long-time diffusivity of the water outside a square array of cylinders (Rayleigh's multipole series, the route of
  Perrins, McKenzie and McPhedran 1979), at a loose and at a dense packing (gap 3 % of the radius);
* volume conservation, the mesh (periodic, wall nodes on the circle, area second order), refusals;
* a wrong wall condition (the Neumann condition on ``u`` instead of on ``m``) is caught.
"""
import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from dmipy_analytic import bloch_torrey_2d as bt2
from dmipy_analytic.bloch_torrey_2d import BlochTorrey2D
from dmipy_analytic.cell_mesh import build_cell_mesh
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.matrix_method import matrix_restricted_signal

D = 2.0e-9


# ----- references --------------------------------------------------------------------------------------------------
def _free_exponent(G, dt):
    """``int q^2 dt`` of a waveform of constant steps, exactly."""
    q = np.concatenate([[0.0], np.cumsum(np.asarray(G, float) * dt * GAMMA)])
    return float(np.sum((q[:-1] ** 2 + q[:-1] * q[1:] + q[1:] ** 2) / 3.0 * dt))


def _lattice_sums(kmax):
    """The sums ``S_2k = sum' (m + i n)^-2k`` of the square lattice by the Weierstrass recursion (``g3 = 0``)."""
    S4 = math.gamma(0.25) ** 8 / (960 * math.pi ** 2)
    c = {2: 60 * S4 / 20, 3: 0.0}
    for k in range(4, kmax + 1):
        c[k] = 3.0 / ((2 * k + 1) * (k - 3)) * sum(c[m] * c[k - m] for m in range(2, k - 1))
    return {2 * k: c[k] / (2 * k - 1) for k in range(2, kmax + 1)}


def rayleigh_square_conductivity(R, n_odd=40):
    """The effective conductivity, relative to the matrix, of a square array (cell side 1) of insulating cylinders of
    radius ``R``: Rayleigh's multipole series (``a_k R^-2k + sum_m C(m+k-1, k) S_(m+k) a_m = -E delta_k1``, odd ``k, m``,
    with the conditionally convergent ``S_2`` taken as ``pi``, the macroscopic field), as in Perrins, McKenzie and
    McPhedran (1979), Proc. R. Soc. Lond. A 369:207. ``sigma = 1 + 2 pi a_1 / E``."""
    S = _lattice_sums(n_odd + 2)
    S[2] = math.pi
    ns = np.arange(1, 2 * n_odd, 2)
    A = np.zeros((n_odd, n_odd))
    for i, k in enumerate(ns):
        for j, m in enumerate(ns):
            A[i, j] = (1.0 if i == j else 0.0) + math.comb(int(m + k - 1), int(k)) * S.get(int(m + k), 0.0) * R ** (m + k)
    b = np.zeros(n_odd)
    b[0] = -R
    x = np.linalg.solve(A, b)                                   # x_n = a_n R^-n for E = 1
    return 1.0 + 2.0 * math.pi * x[0] * R


def test_the_series_reference_itself():
    S = _lattice_sums(6)
    assert S[4] == pytest.approx(3.1512120, abs=1e-6) and S[8] == pytest.approx(4.2557730, abs=1e-6)
    assert S[12] == pytest.approx(3.9388490, abs=1e-6)
    f = 0.03
    R = math.sqrt(f / math.pi)
    assert rayleigh_square_conductivity(R) == pytest.approx((1 - f) / (1 + f), abs=2e-6)   # Maxwell, dilute limit
    # near contact, the lubrication limit sqrt(gap / R) / pi (to the first order in the gap)
    R = 1.0 / 2.01                                                        # gap / R = 0.01
    assert rayleigh_square_conductivity(R, 60) == pytest.approx(math.sqrt(0.01) / math.pi, rel=0.15)


# ----- free water --------------------------------------------------------------------------------------------------
def test_free_water_is_exp_minus_D_int_q2_for_finite_and_instantaneous_pulses():
    L = 16e-6
    free = BlochTorrey2D(L, np.zeros((0, 2)), [], D, tile=4e-6)
    G = np.concatenate([np.ones(4), np.zeros(4), -np.ones(4)]) * 0.05
    errs = []
    for dt in (0.5e-3, 0.25e-3, 0.125e-3):
        s = free.signal(np.repeat(G, int(round(0.5e-3 / dt))), dt, (1.0, 1.0))
        exact = math.exp(-D * _free_exponent(G, 0.5e-3) * 1.0)
        errs.append(abs(s - exact))
        assert abs(s.imag) < 1e-12
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.25) and errs[1] / errs[2] == pytest.approx(4.0, rel=0.25)
    q = 1.0e5
    s = free.signal_instantaneous([0.0, 10e-3], [[q, 0.0], [-q, 0.0]], 10e-3, 1e-3)
    assert s.real == pytest.approx(math.exp(-D * q * q * 10e-3), abs=2e-4)


def test_signal_at_zero_gradient_is_one_and_volume_is_conserved():
    L, R = 16e-6, 5e-6
    for region in ("outside", "inside", "both"):
        m = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region=region, tile=1.5e-6)
        s = m.signal(np.zeros(10), 1e-3)
        assert s == pytest.approx(1.0, abs=1e-12)
        assert m.mass.sum() == pytest.approx(m.area, rel=1e-13)
    # the mean of u under the full operator is conserved at q = 0, and the unbalanced hold changes it
    m = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="outside", tile=1.5e-6)
    u, q = m.run([("hold", 5e-3, 0.0, 0.0)], 1e-3)
    assert np.sum(m.mass * u) / m.area == pytest.approx(1.0, abs=1e-12)


# ----- the closed cylinder (inside water, finite pulses) ------------------------------------------------------------
def _cylinder_case():
    L, R = 16e-6, 5e-6
    G = np.concatenate([np.ones(10), np.zeros(20), -np.ones(10)]) * 0.3            # 5 ms pulses 15 ms apart, 0.5 ms steps
    exact = matrix_restricted_signal("cylinder", G, 0.5e-3, D, 2 * R)
    return L, R, G, exact


def _cylinder_error(refine, sub):
    L, R, G, exact = _cylinder_case()
    m = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="inside", tile=1.2e-6, refine=refine)
    s = m.signal(np.repeat(G, sub), 0.5e-3 / sub, (1.0, 0.0))
    return abs(s) - exact


def test_closed_cylinder_error_falls_fourfold_when_tiles_and_steps_are_halved():
    e = [_cylinder_error(r, r) for r in (1, 2, 4)]
    assert abs(e[2]) < 5e-4
    assert 3.3 < e[0] / e[1] < 5.5 and 3.3 < e[1] / e[2] < 5.5


def test_closed_cylinder_error_falls_fourfold_when_the_tiles_alone_are_halved():
    e = [_cylinder_error(r, 4) for r in (1, 2, 4)]            # steps already fine: 125 us
    assert 3.0 < (e[0] - e[2]) / (e[1] - e[2]) < 6.0       # against the finest as the limit
    assert abs(e[1]) < abs(e[0]) and abs(e[2]) < abs(e[1])


def test_closed_cylinder_error_falls_fourfold_when_the_steps_alone_are_halved():
    L, R, G, exact = _cylinder_case()
    m = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="inside", tile=1.2e-6, refine=2)
    s = [abs(m.signal(np.repeat(G, k), 0.5e-3 / k, (1.0, 0.0))) for k in (1, 2, 4, 8)]
    d1, d2 = s[0] - s[3], s[1] - s[3]                          # against the finest step as the limit
    assert 3.0 < d1 / d2 < 6.0
    d2, d3 = s[1] - s[3], s[2] - s[3]
    assert 3.0 < d2 / d3 < 6.0


# ----- one circle in a roomy cell -------------------------------------------------------------------------------------
_ROOMY_TILES = (0.15e-6, 0.25e-6, 0.35e-6, 0.5e-6)


def _roomy_signal(L, tile, region="inside", R=2e-6):
    G = np.concatenate([np.ones(10), np.zeros(20), -np.ones(10)]) * 0.3
    m = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region=region, tile=tile)
    return abs(m.signal(G, 0.5e-3, (1.0, 0.0))), matrix_restricted_signal("cylinder", G, 0.5e-3, D, 2 * R)


@pytest.mark.parametrize("tile", _ROOMY_TILES)
@pytest.mark.parametrize("L", (12e-6, 20e-6))
def test_one_circle_inside_meshes_in_a_roomy_cell_and_gives_the_signal_of_the_snug_one(L, tile):
    snug, exact = _roomy_signal(6e-6, tile)
    roomy, _ = _roomy_signal(L, tile)
    tile_error = abs(snug - exact)                                    # the tile's own error against the closed cylinder
    # the water inside does not know the cell: the signals differ by a small part of the tile's own error (the interior
    # nodes sit on a lattice over the cell, so the two meshes are not the same one)
    assert abs(roomy - snug) < 0.2 * tile_error
    assert abs(roomy - exact) < 1.2e-2 and abs(roomy - exact) < 1.2 * tile_error     # and is the closed cylinder's


@pytest.mark.parametrize("L", (6e-6, 20e-6))
def test_a_lone_small_circle_in_a_large_cell_meshes_outside_and_conserves_its_water(L):
    R = 0.5e-6
    m = build_cell_mesh(L, [[L / 2, L / 2]], [R], region="outside", tile=0.3e-6)
    A = m.areas()
    assert A.min() > 0 and A.sum() == pytest.approx(L * L, rel=1e-12)
    assert len(m.triangles) == 2 * m.n_nodes
    assert set(np.unique(m.region)) == {-1, 0}
    assert A[m.region == 0].sum() == pytest.approx(math.pi * R * R, rel=2e-2)
    t = m.triangle_coordinates()[m.region == -1]                      # the water outside is tiled up to the tile, far out
    edge = np.max(np.hypot(*(t - np.roll(t, 1, axis=1)).transpose(2, 0, 1)))
    assert edge < 2 * 0.3e-6
    G = np.concatenate([np.ones(4), np.zeros(4), -np.ones(4)]) * 0.3
    sig = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="outside", tile=0.3e-6, mesh=m).signal(G, 0.5e-3)
    assert 0.0 < abs(sig) <= 1.0


# ----- the long-time diffusivity of a square array (Perrins et al. 1979) ----------------------------------------------
def _square_array_diffusivity(R_over_a, refine, tile_over_a=0.1):
    a = 1e-6
    m = BlochTorrey2D(a, [[a / 2, a / 2]], [R_over_a * a], D, tile=tile_over_a * a, gap_tiles=2, refine=refine)
    tau = a * a / D
    return m.long_time_diffusivity(60 * tau, 120 * tau, 0.05 / a, tau) / D


@pytest.mark.parametrize("R_over_a, tile, refines, tol_raw, tol_rich", [
    (0.2523, 0.2, (2, 4), 0.02, 0.003),            # f = 0.2, loose
    (1.0 / 2.03, 0.1, (2, 4), 0.005, 0.0015),      # gap = 0.03 R, f = 0.762, dense
])
def test_square_array_long_time_diffusivity_against_the_multipole_series(R_over_a, tile, refines, tol_raw, tol_rich):
    f = math.pi * R_over_a ** 2
    ref = rayleigh_square_conductivity(R_over_a, 48) / (1.0 - f)          # D_inf / D = sigma / (water fraction)
    coarse, fine = (_square_array_diffusivity(R_over_a, r, tile) for r in refines)
    assert abs(fine / ref - 1.0) < tol_raw and abs(coarse / ref - 1.0) > abs(fine / ref - 1.0)
    rich = fine + (fine - coarse) / 3.0                                      # second order: the error quarters
    assert abs(rich / ref - 1.0) < tol_rich


# ----- the mesh ------------------------------------------------------------------------------------------------------
def test_mesh_is_a_periodic_triangulation_with_nodes_on_the_wall_and_second_order_area():
    a = 1e-6
    R = a / 2.03
    err = []
    for refine in (1, 2, 4):
        m = build_cell_mesh(a, [[a / 2, a / 2]], [R], region="both", tile=1.0 * a, gap_tiles=2, refine=refine)
        assert len(m.triangles) == 2 * m.n_nodes                               # Euler, on the torus
        A = m.areas()
        assert A.min() > 0 and A.sum() == pytest.approx(a * a, rel=1e-12)
        wall = m.points[m.wall_nodes[0]]
        r = np.hypot(*(wall - [a / 2, a / 2]).T)
        assert np.allclose(r, R, rtol=1e-12)                                    # on the circle, not a staircase
        err.append(abs(A[m.region == 0].sum() - math.pi * R * R))
    assert 3.0 < err[0] / err[1] < 5.5 and 3.0 < err[1] / err[2] < 5.5


def test_both_regions_are_kept_apart_and_add_up_by_area():
    L, R = 16e-6, 5e-6
    G = np.concatenate([np.ones(4), np.zeros(4), -np.ones(4)]) * 0.3
    both = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="both", tile=1.5e-6)
    out = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="outside", tile=1.5e-6, mesh=both.mesh)   # the same tiles
    ins = BlochTorrey2D(L, [[L / 2, L / 2]], [R], D, region="inside", tile=1.5e-6, mesh=both.mesh)
    parts = both.signal(G, 0.5e-3, by_region=True)
    assert set(parts) == {-1, 0}
    total = sum(parts.values())
    area = out.area + ins.area
    assert total == pytest.approx((out.signal(G, 0.5e-3) * out.area + ins.signal(G, 0.5e-3) * ins.area) / area, abs=1e-9)
    assert total == pytest.approx(both.signal(G, 0.5e-3), abs=1e-12)
    assert parts[0] * area / ins.area == pytest.approx(ins.signal(G, 0.5e-3), abs=1e-9)


def test_refusals():
    L = 16e-6
    with pytest.raises(ValueError, match="touches or overlaps|overlaps or touches"):
        BlochTorrey2D(L, [[4e-6, 8e-6], [9e-6, 8e-6]], [5e-6, 5e-6], D, tile=2e-6)
    m = BlochTorrey2D(L, [[L / 2, L / 2]], [5e-6], D, tile=2e-6)
    with pytest.raises(ValueError, match="not balanced"):
        m.signal(np.ones(3) * 0.1, 1e-3)
    with pytest.raises(ValueError, match="region"):
        BlochTorrey2D(L, [[L / 2, L / 2]], [5e-6], D, region="shell", tile=2e-6)


# ----- the plant: a wrong wall condition is caught -----------------------------------------------------------------
def test_a_wrong_wall_condition_is_caught_by_the_cylinder_comparison(monkeypatch):
    good = _cylinder_error(2, 2)
    assert abs(good) < 2e-3
    # the Neumann condition on u (grad u . n = 0), which is the wall of a different physical problem (the magnetisation
    # would feel a wall that is not impermeable to the phase): the convection form without its wall term
    monkeypatch.setattr(bt2, "_convection", lambda C: 2.0 * C)
    bad = _cylinder_error(2, 2)
    assert abs(bad) > 0.02 and abs(bad) > 10 * abs(good)


# ----- the long-time diffusivity as one elliptic problem per direction (homogenisation) ------------------------------
_UNEQUAL = ([[0.27e-6, 0.30e-6], [0.72e-6, 0.66e-6]], [0.18e-6, 0.24e-6])          # two unequal circles in a cell of 1 um


def _homogenised_square_array(R_over_a, tile_over_a, tolerance):
    a = 1e-6
    return bt2.homogenised_diffusivity(a, [[a / 2, a / 2]], [R_over_a * a], tile=tile_over_a * a, tolerance=tolerance,
                                       max_levels=5)


@pytest.mark.parametrize("R_over_a, tile, tolerance, tol_rel", [
    (0.2523, 0.2, 1e-3, 2e-3),                 # f = 0.2, loose
    (1.0 / 2.03, 0.1, 5e-4, 6e-3),             # gap = 0.03 R, f = 0.762: loose, the estimate from a sequence of meshes
])
def test_homogenised_diffusivity_of_a_square_array_against_the_multipole_series(R_over_a, tile, tolerance, tol_rel):
    f = math.pi * R_over_a ** 2
    ref = rayleigh_square_conductivity(R_over_a, 48) / (1.0 - f)            # per unit of WATER
    r = _homogenised_square_array(R_over_a, tile, tolerance)
    assert r.error <= tolerance and len(r.levels) >= 2 and r.levels[-1] == 2.0 ** (len(r.levels) - 1)
    assert np.allclose(r.tensor, np.diag([r.tensor[0, 0]] * 2), atol=1e-4)  # a square array is isotropic
    assert abs(r.tensor[0, 0] / ref - 1.0) < tol_rel
    assert abs(r.tensor[0, 0] - ref) <= r.error                             # the miss lies within the stated error


@pytest.mark.parametrize("changes, error", [
    ([0.03], 0.03),                            # one halving: how fast it falls is unknown
    ([0.04, 0.01], 0.01 / 3),                  # second order
    ([0.08, 0.01], 0.01 / 3),                  # a lucky fall by 8 is not believed
    ([0.02, 0.01], 0.01),                      # first order, as in a gap the mesh does not resolve yet
    ([0.015, 0.01], 0.02),
    ([0.01, 0.01], math.inf),                  # no fall, no statement
])
def test_the_stated_error_follows_the_fall_of_the_changes(changes, error):
    assert bt2._halving_error(changes) == pytest.approx(error)


def test_homogenised_diffusivity_agrees_with_the_decay_between_two_long_times_on_unequal_circles():
    centers, radii = _UNEQUAL
    a = 1e-6
    r = bt2.homogenised_diffusivity(a, centers, radii, tile=0.2 * a, tolerance=2e-3, max_levels=4)
    m = BlochTorrey2D(a, centers, radii, D, tile=0.2 * a, gap_tiles=2, refine=r.levels[-1])    # the same finest mesh
    assert m.n_nodes == r.nodes[-1]
    tau = a * a / D
    d_walk = {}
    for name, d in (("x", (1.0, 0.0)), ("y", (0.0, 1.0)), ("xy", (1.0, 1.0))):
        d_walk[name] = m.long_time_diffusivity(60 * tau, 120 * tau, 0.05 / a, tau, d) / D
    T = r.tensor
    assert d_walk["x"] == pytest.approx(T[0, 0], rel=5e-3)
    assert d_walk["y"] == pytest.approx(T[1, 1], rel=5e-3)
    assert d_walk["xy"] == pytest.approx(0.5 * (T[0, 0] + T[1, 1]) + T[0, 1], rel=5e-3)   # d.T.d with d = (1, 1)/sqrt 2
    assert abs(T[0, 1]) > 1e-3                                             # the cell is not isotropic: the test has teeth
    assert 0.0 < T[0, 0] < 1.0 and 0.0 < T[1, 1] < 1.0


def test_a_cell_with_no_circle_gives_the_identity():
    r = bt2.homogenised_diffusivity(1e-6, np.zeros((0, 2)), [], tile=0.5e-6)
    assert np.array_equal(r.tensor, np.eye(2)) and r.error == 0.0 and r.levels == (1.0, 2.0)


def test_the_tensor_is_symmetric_and_follows_the_geometry_when_x_and_y_are_swapped():
    centers, radii = _UNEQUAL
    a = 1e-6
    r = bt2.homogenised_diffusivity(a, centers, radii, tile=0.2 * a, tolerance=2e-3, max_levels=4)
    sw = bt2.homogenised_diffusivity(a, np.asarray(centers)[:, ::-1], radii, tile=0.2 * a, tolerance=2e-3, max_levels=4)
    for t in r.tensors:
        assert t[0, 1] == pytest.approx(t[1, 0], abs=1e-10)
    assert abs(r.tensor[0, 0] - r.tensor[1, 1]) > 1e-3                    # anisotropic, so the swap is a real test
    assert sw.tensor[0, 0] == pytest.approx(r.tensor[1, 1], abs=3e-3)
    assert sw.tensor[1, 1] == pytest.approx(r.tensor[0, 0], abs=3e-3)
    assert sw.tensor[0, 1] == pytest.approx(r.tensor[0, 1], abs=3e-3)


def test_homogenised_diffusivity_refuses_by_name_when_the_error_is_not_reached():
    centers, radii = _UNEQUAL
    with pytest.raises(bt2.NotConvergedError, match=r"did not reach the error 1e-09 within 2 levels"):
        bt2.homogenised_diffusivity(1e-6, centers, radii, tile=0.2e-6, tolerance=1e-9, max_levels=2)
    with pytest.raises(ValueError, match="max_levels"):
        bt2.homogenised_diffusivity(1e-6, centers, radii, tile=0.2e-6, max_levels=1)
    with pytest.raises(ValueError, match="tolerance"):
        bt2.homogenised_diffusivity(1e-6, centers, radii, tile=0.2e-6, tolerance=0.0)


def test_homogenised_diffusivity_is_per_unit_of_water_and_its_cg_route_agrees_with_the_direct_one():
    centers, radii = _UNEQUAL
    a = 1e-6
    kw = dict(tile=0.3 * a, tolerance=5e-3, max_levels=4)
    direct = bt2.homogenised_diffusivity(a, centers, radii, solver="direct", **kw)
    cg = bt2.homogenised_diffusivity(a, centers, radii, solver="cg", **kw)
    assert np.allclose(direct.tensor, cg.tensor, atol=1e-7)
    water = 1.0 - math.pi * sum(r * r for r in radii) / a ** 2
    assert 0.0 < water < 1.0 and direct.tensor[0, 0] > 1.0 - water          # not the per-area conductivity (about T*water)


# ----- the plants: the wall flux condition left out; the mean over the area instead of the water --------------------
def test_homogenised_diffusivity_catches_the_wall_flux_condition_left_out(monkeypatch):
    good = _homogenised_square_array(1.0 / 2.03, 0.1, 5e-4).tensor[0, 0]
    ref = rayleigh_square_conductivity(1.0 / 2.03, 48) / (1.0 - math.pi / 2.03 ** 2)
    assert abs(good / ref - 1.0) < 6e-3
    real = bt2._flux_load

    def without_the_wall(model, k):
        g = real(model, k)
        g[np.concatenate(model.mesh.wall_nodes)] = 0.0                     # no flux condition: the load of the wall is gone
        return g
    monkeypatch.setattr(bt2, "_flux_load", without_the_wall)
    bad = _homogenised_square_array(1.0 / 2.03, 0.1, 5e-4).tensor[0, 0]
    assert abs(bad / ref - 1.0) > 0.5


def test_homogenised_diffusivity_catches_the_mean_taken_over_the_area_instead_of_the_water(monkeypatch):
    class Cell:                                                             # the same model, its area read as the cell's
        def __init__(self, model):
            self._m = model
            self.area = model.L ** 2

        def __getattr__(self, name):
            return getattr(self._m, name)
    real = bt2._tensor
    monkeypatch.setattr(bt2, "_tensor", lambda model: real(Cell(model)))
    f = math.pi / 2.03 ** 2
    ref = rayleigh_square_conductivity(1.0 / 2.03, 48) / (1.0 - f)
    bad = _homogenised_square_array(1.0 / 2.03, 0.1, 5e-4)
    assert abs(bad.tensor[0, 0] / ref - 1.0) > 0.2                          # off by the water fraction, about 0.24
