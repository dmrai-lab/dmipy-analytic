"""Make ``reference.json``: the even-order Watson zonal ratios r_l = J_l(kappa) / J_0(kappa) for l <= 48 at strong
concentration, to 50 digits.

    r_l = int_0^1 P_l(x) exp(kappa (x^2 - 1)) dx / int_0^1 exp(kappa (x^2 - 1)) dx          (P_l the Legendre polynomial)

evaluated with mpmath at 50 digits (a development tool: mpmath is not a dependency of the package or of its tests; the
tests read the committed ``reference.json``, whose sha256 they check). With s = 1 - x the weight is
exp(-kappa s (2 - s)), a layer of width 1/kappa at s = 0, so the quadrature is split on a geometric ladder of panels
from 1/(4 kappa) up to 1. The kappas are the float values themselves (``repr``), the first being the float just above
700, where the large-kappa branch used to start.

    python tests/data/watson_large_kappa/make_reference.py tests/data/watson_large_kappa/reference.json
"""
import json
import sys

import mpmath as mp
import numpy as np

# The code hands over from the recurrence to the series above max(700, l_top (l_top + 1)): 700 for l_max = 2 and 8,
# 702 for 26, 1190 for 34 and 2352 for 48; each of those with the float above. 600 (l_max = 2), 7200 (l_max = 8) and
# 235200 (l_max = 48) are where an earlier version handed over (100 l_top (l_top + 1)), 119000 where it ran the recurrence
# at l_max = 34 and 229949.33333333334 where it was worst at l_max = 48; 1640 is the worst the recurrence reached.
HANDOVERS = (600.0, 700.0, 702.0, 1190.0, 2352.0, 7200.0, 235200.0)
KAPPAS = tuple(sorted({float(np.nextafter(700.0, 1e9)), 701.0, 1e3, 2e3, 1e4, 1e5, 1e6, 3e6, 1e7, 1e9,
                       1640.0, 119000.0, 229949.33333333334}
                      | set(HANDOVERS) | {float(np.nextafter(k, 1e9)) for k in HANDOVERS}
                      | {float(np.nextafter(k, 0.0)) for k in HANDOVERS}))
L_MAX = 48
DIGITS = 50


def ratios(kappa):
    """``[r_0, r_2, ..., r_L_MAX]`` as 40-significant-digit strings."""
    k = mp.mpf(kappa)
    edges = [mp.mpf(0)]
    e = 1 / (4 * k)
    while e < 1:
        edges.append(e)
        e *= 2
    edges.append(mp.mpf(1))

    def J(l):
        return mp.quad(lambda s: mp.legendre(l, 1 - s) * mp.exp(-k * s * (2 - s)), edges)

    j0 = J(0)
    return [mp.nstr(J(l) / j0, 40) for l in range(0, L_MAX + 1, 2)]


if __name__ == "__main__":
    mp.mp.dps = DIGITS
    out = {"definition": "r_l = J_l(kappa)/J_0(kappa), J_l = int_0^1 P_l(x) exp(kappa (x^2 - 1)) dx, 50-digit mpmath",
           "orders": list(range(0, L_MAX + 1, 2)), "ratios": {repr(k): ratios(k) for k in KAPPAS}}
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
