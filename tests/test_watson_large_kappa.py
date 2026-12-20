"""The Watson zonal ratios at strong concentration (kappa above 700, where the recurrence used to hand over to a
two-term large-kappa expansion) against two oracles that share nothing with the code. The bound is a worst relative
error of 5e-14 for every l <= l_max <= 48 and kappa up to 1e6, on both sides of every hand-over from the recurrence to
the series (kappa = max(700, l_top (l_top + 1)): 700 for l_max <= 24, 702 for 26, 1190 for 34, 2352 for 48):

* the committed 50-digit mpmath table ``tests/data/watson_large_kappa/reference.json`` (made by ``make_reference.py``;
  the sha256 is checked), l <= 48, at the float just above 700, at 701, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7 and 1e9, on
  both sides of each hand-over, and at the points where earlier versions were worst;
* a composite Gauss-Legendre quadrature of the density against P_l, in the variable s = 1 - x on panels that double in
  width from 1/(4 kappa), which resolves the layer of width 1/kappa the weight exp(-kappa s (2 - s)) lives in.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

special = pytest.importorskip("scipy.special")                  # the form's own extra

from dmipy_analytic.orientation import watson_zonal_ratios

DATA = Path(__file__).resolve().parent / "data" / "watson_large_kappa" / "reference.json"
DATA_SHA256 = "98488cfca5bef47b98e64a695bffc76195b6b29ce88619a88a2ae3e18597457f"
L_TOP = 48
JUST_ABOVE_700 = float(np.nextafter(700.0, np.inf))
HANDOVER = {2: 700.0, 8: 700.0, 26: 702.0, 34: 1190.0, 48: 2352.0}      # max(700, l_top (l_top + 1)) for these l_max
EDGES = sorted({k for h in HANDOVER.values() for k in (float(np.nextafter(h, 0.0)), h, float(np.nextafter(h, np.inf)))})
# where an earlier version handed over (100 l_top (l_top + 1)): 600 for l_max = 2, 7200 for 8, 235200 for 48
OLD_EDGES = [k for h in (600.0, 7200.0, 235200.0) for k in (float(np.nextafter(h, 0.0)), h, float(np.nextafter(h, np.inf)))]
EXTRA = [1640.0, 119000.0, 229949.33333333334]            # the worst points of earlier versions, l_max = 48 and 34
RTOL = 5e-14                                    # the stated bound; the measured worst is 1.4e-14 (the recurrence, kappa ~ 2e3)


def _table():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DATA_SHA256
    d = json.loads(DATA.read_text())
    assert d["orders"] == list(range(0, L_TOP + 1, 2))
    return {float(k): np.array([float(x) for x in v]) for k, v in d["ratios"].items()}


def _quadrature_ratios(kappa, l_top=L_TOP, order=24):
    x, w = np.polynomial.legendre.leggauss(order)
    edges = [0.0]
    e = 1.0 / (4.0 * kappa)
    while e < 1.0:
        edges.append(e)
        e *= 2.0
    edges = np.array(edges + [1.0])
    half = np.diff(edges)[:, None] / 2
    s = ((edges[:-1, None] + edges[1:, None]) / 2 + half * x).ravel()
    wt = (half * w).ravel() * np.exp(-kappa * s * (2.0 - s))
    J = np.array([np.dot(wt, special.eval_legendre(l, 1.0 - s)) for l in range(0, l_top + 1, 2)])
    return J / J[0]


def test_the_table_is_the_committed_file_and_holds_the_kappas_asked_for():
    table = _table()
    assert sorted(table) == sorted({JUST_ABOVE_700, 701.0, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7, 1e9, *EDGES, *OLD_EDGES,
                                    *EXTRA})
    assert all(len(r) == L_TOP // 2 + 1 and r[0] == 1.0 for r in table.values())


def test_the_quadrature_oracle_agrees_with_the_mpmath_table():
    """The two oracles agree with each other, so the tests below stand on both."""
    for kappa, ref in _table().items():
        if kappa <= 1e6:
            np.testing.assert_allclose(_quadrature_ratios(kappa), ref, rtol=1e-13, atol=0, err_msg=repr(kappa))


@pytest.mark.parametrize("kappa", sorted({JUST_ABOVE_700, 701.0, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7, 1e9, *EDGES, *OLD_EDGES,
                                          *EXTRA}))
def test_the_zonal_ratios_above_700_match_the_50_digit_table_to_l48(kappa):
    got = watson_zonal_ratios(kappa, l_max=L_TOP)
    ref = _table()[kappa]
    # rtol only (atol=0): every ratio here is O(1), and an absolute floor would hide a collapsed one
    np.testing.assert_allclose(got, ref, rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [JUST_ABOVE_700, 701.0, 1e3, 1e4, 1e5])
def test_the_zonal_ratios_above_700_match_the_quadrature_oracle_to_l48(kappa):
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=L_TOP), _quadrature_ratios(kappa), rtol=1e-13, atol=0)  # its own accuracy


@pytest.mark.parametrize("l_max", [2, 8, 26, 34, 48])
def test_both_sides_of_every_handover_hold_the_bound(l_max):
    """Each l_max hands over at its own kappa: the recurrence side (the float below, the point) and the series side."""
    h = HANDOVER[l_max]
    for kappa in (float(np.nextafter(h, 0.0)), h, float(np.nextafter(h, np.inf))):
        ref = _table()[kappa]
        np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=l_max), ref[:l_max // 2 + 1], rtol=RTOL, atol=0,
                                   err_msg=f"l_max={l_max} kappa={kappa!r}")


@pytest.mark.parametrize("kappa", [700.0, 701.0])
def test_review_worst_l2_at_700_and_701(kappa):
    """The recurrence gave 1.99e-13 here at l_max = 2, l = 2 (start 8 sqrt(kappa))."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=2), _table()[kappa][:2], rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [600.0, float(np.nextafter(600.0, np.inf))])
def test_review_worst_l2_where_the_old_series_took_over(kappa):
    """The four-term series took over above 600 at l_max = 2 and gave 4.31e-13."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=2), _table()[kappa][:2], rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [229949.33333333334, 235200.0, float(np.nextafter(235200.0, np.inf))])
def test_review_worst_l48_near_the_old_handover(kappa):
    """l_max = 48 gave 1.81e-13 at 229949.33333333334, l = 2 (the recurrence, 8 sqrt(kappa) start)."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=L_TOP), _table()[kappa], rtol=RTOL, atol=0)


def test_review_worst_l34_at_the_old_handover():
    """The recurrence gave 1.08e-13 at 119000 for l_max = 34."""
    np.testing.assert_allclose(watson_zonal_ratios(119000.0, l_max=34), _table()[119000.0][:18], rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [JUST_ABOVE_700, 701.0, 1e3, 1e4, 1e5])
def test_the_zonal_ratios_above_700_match_the_quadrature_oracle_to_l48(kappa):
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=L_TOP), _quadrature_ratios(kappa), rtol=1e-13, atol=0)  # its own accuracy


@pytest.mark.parametrize("l_max", [2, 8, 26, 34, 48])
def test_both_sides_of_every_handover_hold_the_bound(l_max):
    """Each l_max hands over at its own kappa: the recurrence side (the float below, the point) and the series side."""
    h = HANDOVER[l_max]
    for kappa in (float(np.nextafter(h, 0.0)), h, float(np.nextafter(h, np.inf))):
        ref = _table()[kappa]
        np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=l_max), ref[:l_max // 2 + 1], rtol=RTOL, atol=0,
                                   err_msg=f"l_max={l_max} kappa={kappa!r}")


@pytest.mark.parametrize("kappa", [700.0, 701.0])
def test_review_worst_l2_at_700_and_701(kappa):
    """The recurrence gave 1.99e-13 here at l_max = 2, l = 2 (start 8 sqrt(kappa))."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=2), _table()[kappa][:2], rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [600.0, float(np.nextafter(600.0, np.inf))])
def test_review_worst_l2_where_the_old_series_took_over(kappa):
    """The four-term series took over above 600 at l_max = 2 and gave 4.31e-13."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=2), _table()[kappa][:2], rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [229949.33333333334, 235200.0, float(np.nextafter(235200.0, np.inf))])
def test_review_worst_l48_near_the_old_handover(kappa):
    """l_max = 48 gave 1.81e-13 at 229949.33333333334, l = 2 (the recurrence, 8 sqrt(kappa) start)."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=L_TOP), _table()[kappa], rtol=RTOL, atol=0)


def test_review_worst_l34_at_the_old_handover():
    """The recurrence gave 1.08e-13 at 119000 for l_max = 34."""
    np.testing.assert_allclose(watson_zonal_ratios(119000.0, l_max=34), _table()[119000.0][:18], rtol=RTOL, atol=0)


def test_the_tabulated_handovers_are_the_code_s():
    """The edge tests above sit on the code's hand-overs; if the rule moves they must be moved with it."""
    from dmipy_analytic import orientation
    for l_max, kappa in HANDOVER.items():
        assert orientation._series_handover(l_max) == kappa


def test_the_reported_case_just_above_the_switch():
    """The ratio at l = 48 used to be 0.16000000000000014 here, against 0.431207165335541."""
    got = watson_zonal_ratios(JUST_ABOVE_700, l_max=L_TOP)[-1]
    assert got == pytest.approx(0.431207165335541, rel=1e-13, abs=0)


def test_the_ratios_do_not_jump_across_700():
    """The old switch was a cliff: 63 % at l = 48 between the neighbouring floats."""
    below = watson_zonal_ratios(700.0, l_max=L_TOP)
    above = watson_zonal_ratios(JUST_ABOVE_700, l_max=L_TOP)
    np.testing.assert_allclose(above, below, rtol=1e-12, atol=0)


@pytest.mark.parametrize("kappa", [1e6, 3e6, 1e7, 1e9, 1e15, 1e300])
def test_the_ratios_are_finite_and_cheap_at_any_concentration(kappa):
    """No loop that grows with sqrt(kappa) without bound, and no overflow."""
    with np.errstate(all="raise"):
        got = watson_zonal_ratios(kappa, l_max=L_TOP)
    assert np.all(np.isfinite(got)) and got[0] == 1.0
    assert np.all(np.diff(got) <= 0) and got[-1] > 0.99 * (1 - 2352 / (4 * kappa)) - 1e-12
