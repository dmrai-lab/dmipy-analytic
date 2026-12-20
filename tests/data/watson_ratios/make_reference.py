"""Make ``reference.json``: the even-order Watson zonal ratios r_l = J_l(kappa) / J_0(kappa) to 80 digits.

    J_l(kappa) = integral_0^1 P_l(x) exp(kappa x^2) dx           (P_l the Legendre polynomial)

evaluated with mpmath at 80 digits (a development tool: mpmath is not a dependency of the package or of its tests;
the tests read the committed ``reference.json``, whose sha256 they check).

    python tests/data/watson_ratios/make_reference.py tests/data/watson_ratios/reference.json
"""
import json
import sys

import mpmath as mp

KAPPAS = ("0.5", "2.0", "7.0", "16.0", "128.0", "699.0")
L_MAX = 16
DIGITS = 80


def ratios(kappa):
    """``[r_0, r_2, ..., r_L_MAX]`` as 40-significant-digit strings."""
    k = mp.mpf(kappa)
    # the integrand is smooth and monotone-weighted; split the interval so the quadrature resolves exp(k x^2) and P_l
    nodes = mp.linspace(0, 1, 33)

    def J(l):
        return mp.quad(lambda x: mp.legendre(l, x) * mp.exp(k * x * x), nodes)

    j0 = J(0)
    return [mp.nstr(J(l) / j0, 40) for l in range(0, L_MAX + 1, 2)]


if __name__ == "__main__":
    mp.mp.dps = DIGITS
    out = {"definition": "r_l = J_l(kappa)/J_0(kappa), J_l = int_0^1 P_l(x) exp(kappa x^2) dx, 80-digit mpmath",
           "orders": list(range(0, L_MAX + 1, 2)), "ratios": {k: ratios(k) for k in KAPPAS}}
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
