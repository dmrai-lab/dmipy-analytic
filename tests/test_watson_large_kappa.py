"""The Watson zonal ratios at strong concentration (kappa above 700, where the recurrence used to hand over to a
two-term large-kappa expansion) against two oracles that share nothing with the code:

* the committed 50-digit mpmath table ``tests/data/watson_large_kappa/reference.json`` (made by ``make_reference.py``;
  the sha256 is checked), l <= 48, at the float just above 700, at 701, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7 and 1e9, and on both sides of the hand-over from the recurrence to the
  series (kappa = 100 l_top (l_top + 1): 7200 for l <= 8, 235200 for l <= 48);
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
DATA_SHA256 = "f2117c7a542407b97d075fcc494de94e9d9069e8e41d4f2462d35597db204e4f"
L_TOP = 48
JUST_ABOVE_700 = float(np.nextafter(700.0, np.inf))
SWITCH_8, SWITCH_48 = 7200.0, 235200.0        # 100 l_top (l_top + 1): above these the series replaces the recurrence
EDGES = [SWITCH_8, float(np.nextafter(SWITCH_8, np.inf)), SWITCH_48, float(np.nextafter(SWITCH_48, np.inf))]
RTOL = 1e-13                                    # the recurrence holds 1e-14 relative below 700; the same bar above it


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
    assert sorted(table) == sorted([JUST_ABOVE_700, 701.0, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7, 1e9] + EDGES)
    assert all(len(r) == L_TOP // 2 + 1 and r[0] == 1.0 for r in table.values())


def test_the_quadrature_oracle_agrees_with_the_mpmath_table():
    """The two oracles agree with each other, so the tests below stand on both."""
    for kappa, ref in _table().items():
        if kappa <= 1e6:
            np.testing.assert_allclose(_quadrature_ratios(kappa), ref, rtol=1e-13, atol=0, err_msg=repr(kappa))


@pytest.mark.parametrize("kappa", [JUST_ABOVE_700, 701.0, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7, 1e9] + EDGES)
def test_the_zonal_ratios_above_700_match_the_50_digit_table_to_l48(kappa):
    got = watson_zonal_ratios(kappa, l_max=L_TOP)
    ref = _table()[kappa]
    # rtol only (atol=0): every ratio here is O(1), and an absolute floor would hide a collapsed one
    np.testing.assert_allclose(got, ref, rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", [JUST_ABOVE_700, 701.0, 1e3, 1e4, 1e5])
def test_the_zonal_ratios_above_700_match_the_quadrature_oracle_to_l48(kappa):
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=L_TOP), _quadrature_ratios(kappa), rtol=RTOL, atol=0)


@pytest.mark.parametrize("kappa", EDGES[:2])
def test_both_sides_of_the_handover_hold_at_low_l_max(kappa):
    """l_max = 8 hands over at 7200: the same accuracy on the recurrence side and on the series side."""
    np.testing.assert_allclose(watson_zonal_ratios(kappa, l_max=8), _table()[kappa][:5], rtol=RTOL, atol=0)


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
