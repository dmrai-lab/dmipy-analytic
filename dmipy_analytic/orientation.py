"""The Watson and Bingham orientation distributions in closed form: their normalisation and their exact coefficients
in the real spherical-harmonic basis of :mod:`dmipy_analytic.harmonics`.

**Watson.** For ``W(n; mu, kappa) ~ exp(kappa (n.mu)^2)`` the coefficients are

    c_l^m = Y_l^m(mu) * r_l(kappa),      r_l = J_l(kappa) / J_0(kappa),      J_l(kappa) = int_{-1}^{1} P_l(t) e^{kappa t^2} dt

with the zonal ratios ``r_l`` from a downward (Miller) recurrence (no quadrature, no hyp1f1 overflow) and, above
``max(700, l_top (l_top + 1))``, from the large-``kappa`` series in ``1/kappa`` to its twelfth order. Against a 50-digit
reference the relative error is at most 1.4e-14 for every ``l <= l_max <= 48`` and ``kappa`` up to 1e6, on both sides of
the hand-over. Assumes ``kappa >= 0`` (a concentrated Watson; the girdle is not here).
Source: Kaden, Knosche and Anwander (2007), *Parametric spherical deconvolution*, NeuroImage 37:474-488.

**Bingham.** For ``exp(-k1 (n.e1)^2 - k2 (n.e2)^2)`` in a frame whose third column is the pose axis, the exponent is
``A(t) + B(t) cos(2 phi)`` in the polar cosine ``t`` about that axis, so the azimuthal integral closes in modified
Bessel functions, ``int_0^{2 pi} e^{A + B cos 2 phi} cos(2 q phi) dphi = 2 pi e^A I_q(B)``, and what is left is one
smooth integral in ``t``, taken on 32 Gauss-Legendre nodes: machine precision over any physical concentration. Equal
concentrations give the Watson of that concentration. Assumes ``k1, k2 >= 0`` (larger is tighter).

The forms need scipy's special functions (the ``special`` extra), imported inside them.
"""
import functools
import math
from fractions import Fraction

import numpy as np
from numpy.polynomial.legendre import leggauss

from ._extras import need

__all__ = ['watson_zonal_ratios', 'watson_sh', 'bingham_normalization', 'bingham_canonical_sh', 'bingham_sh']


# Where the large-kappa series takes over from the recurrence. The recurrence's rounding error grows slowly with kappa
# and is scattered from one kappa to the next (about 1e-15 up to kappa = 700, 1e-14 near 2e3, 3e-14 near 4e3, 1e-13 and
# worse beyond 1e5: it has to run 5 sqrt(kappa) levels); the series' truncation error falls like (l_top (l_top + 1) /
# kappa)^terms. With 13 terms the series is accurate to rounding (below 1e-16) from kappa = l_top (l_top + 1) on, and
# for l_max = 2 from 700, so it serves every kappa above max(_SERIES_KAPPA_FLOOR, _SERIES_KAPPA_PER_L * l_top (l_top
# + 1)): 700 for l_max <= 24, 2352 for l_max = 48. The recurrence then never runs where its error is above 1.4e-14
# (l <= 48; measured against a 50-digit oracle in tests/test_watson_large_kappa.py).
_SERIES_KAPPA_FLOOR = 700.0
_SERIES_KAPPA_PER_L = 1.0
_SERIES_TERMS = 13          # powers 1/kappa^0 ... 1/kappa^12
# The recurrence starts this many levels (a constant plus a multiple of sqrt(kappa)) above the top level: the unwanted
# solution decays like exp(-2 level / sqrt(kappa)), so 5 sqrt(kappa) levels leave a seed error far below rounding,
# and every level beyond that only adds rounding.
_START_PAD = 30
_START_PER_SQRT_KAPPA = 5.0


def _series_handover(l_top):
    """The concentration above which the series is used for orders up to ``l_top``."""
    return max(_SERIES_KAPPA_FLOOR, _SERIES_KAPPA_PER_L * l_top * (l_top + 1))


@functools.lru_cache(maxsize=None)
def _series_coefficients(n_terms):
    r"""``C[n][i]``: the coefficient of ``L^i / kappa^n`` in the large-kappa series of ``r_l``, ``L = l (l + 1)``.

    With x = 1 - u, P_l(1 - u) = sum_k (-1)^k prod_{j=1..k} (L - j (j - 1)) / (k!^2 2^k) u^k and the weight
    exp(kappa (x^2 - 1)) = exp(-2 kappa u) exp(kappa u^2), expanded in powers of kappa u^2, J_l is, term by term
    through int_0^inf u^n exp(-2 kappa u) du = n! / (2 kappa)^(n+1), the sum over k, m of
    c_k(L) kappa^m / m! * (k + 2m)! / (2 kappa)^(k + 2m + 1), the term of order kappa^-(k+m+1) (the upper limit of the
    integral changes it by an exponentially small amount). The ratio to J_0 is taken as a power series in exact
    rational arithmetic, so each coefficient is a correctly rounded float."""
    def mul(p, q):
        out = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, x in enumerate(p):
            for j, y in enumerate(q):
                out[i + j] += x * y
        return out

    c = []                                              # c_k as polynomials in L
    poly = [Fraction(1)]
    for k in range(n_terms):
        if k:
            poly = mul(poly, [Fraction(-k * (k - 1)), Fraction(1)])
        c.append([x * (-1) ** k / (math.factorial(k) ** 2 * 2 ** k) for x in poly])
    S = []                                              # S_n(L): J_l's coefficient of kappa^-(n+1)
    for n in range(n_terms):
        tot = [Fraction(0)] * (n + 1)
        for k in range(n + 1):
            m = n - k
            f = Fraction(math.factorial(k + 2 * m), math.factorial(m) * 2 ** (k + 2 * m + 1))
            for i, x in enumerate(c[k]):
                tot[i] += x * f
        S.append(tot)
    # the ratio: R_n = (S_n - sum_{j >= 1} S_j(0) R_{n-j}) / S_0(0)
    R: list[list[Fraction]] = []
    for n in range(n_terms):
        row = list(S[n]) + [Fraction(0)] * (n_terms - len(S[n]))
        for j in range(1, n + 1):
            for i, x in enumerate(R[n - j]):
                row[i] -= S[j][0] * x
        R.append([x / S[0][0] for x in row])
    return [[float(x) for x in row] for row in R]


def _large_kappa_ratios(kappa, n_levels):
    r"""``r_l`` for l = 0, 2, ... by the large-kappa series in ``1/kappa`` with ``_SERIES_TERMS`` terms
    (:func:`_series_coefficients`): r_l = 1 - L/(4k) + L (L - 10)/(32 k^2) + ..., ``L = l (l + 1)``."""
    L = np.array([2.0 * m * (2.0 * m + 1.0) for m in range(n_levels)])
    e = 1.0 / kappa
    r = np.zeros(n_levels)
    for row in reversed(_series_coefficients(_SERIES_TERMS)):       # Horner in 1/kappa, each coefficient a polynomial in L
        poly = np.zeros(n_levels)
        for x in reversed(row):
            poly = poly * L + x
        r = r * e + poly
    return r


def watson_zonal_ratios(kappa, l_max=8):
    r"""Zonal harmonic ratios r_l = J_l(kappa) / J_0(kappa) for even l, by a downward (Miller) recurrence.

    For a Watson ODF aligned on z the SH coefficients are
    c_l^0 = sqrt((2l+1)/(4 pi)) * r_l.  Only even orders are non-zero.

    The recurrence is rescaled as it runs, so it does not overflow at any concentration. Above ``kappa = max(700,
    l_top (l_top + 1))`` (``l_top`` the highest order asked for: 700 for ``l_max <= 24``, 2352 for 48) the large-kappa
    series in 1/kappa is used instead, to its twelfth order (:func:`_large_kappa_ratios`): it is accurate to rounding
    (below 1e-16) from there on, where the recurrence's own rounding error has grown to 1e-14 and beyond. Measured
    against a 50-digit reference, the worst relative error is 1.4e-14 for every ``l <= l_max <= 48`` and ``kappa`` in
    [0, 1e6] (the recurrence side of the hand-over; the series side 1e-16 or better).
    """
    need("scipy.special")          # the recurrence itself is numpy-only; the form keeps asking for the special extra
    # the working precision is float64 whatever the caller's type: in float32 the downward arithmetic overflows before
    # the rescale (and the 700 threshold does not survive the cast); float() also takes numpy scalars and 0-d arrays
    kappa = float(kappa)
    n_levels = l_max // 2 + 1
    r = np.zeros(n_levels)
    r[0] = 1.0

    if kappa < 1e-12:
        return r

    l_top = 2 * (n_levels - 1)
    if kappa > _series_handover(l_top):
        return _large_kappa_ratios(kappa, n_levels)

    # Miller (downward) recurrence. The upward recurrence for J_l is unstable where r_l is the minimal solution
    # (high l, small kappa: it lost ~5e-3 at kappa = 1, l = 24); run downward, from a start `pad` levels above the
    # top level, the other solution decays and the ratios keep full relative accuracy. The pad grows like sqrt(kappa)
    # because the ratios stay near one over ~sqrt(kappa) levels. Rescaled on the way so nothing over- or underflows.
    top = n_levels - 1 + _START_PAD + int(_START_PER_SQRT_KAPPA * np.sqrt(kappa))
    J = np.zeros(n_levels)
    j_up, k_up = 0.0, 1.0                                    # (J, K) at level `top`: any start, the error dies out
    for m in range(top - 1, -1, -1):
        k_m = k_up + (4 * m + 5) * j_up / (2.0 * kappa)
        j_m = ((4 * m + 3) * k_m - (2 * m + 2) * j_up) / (2 * m + 1)
        j_up, k_up = j_m, k_m
        scale = max(abs(j_up), abs(k_up))
        if scale > 1e100:
            j_up, k_up, J = j_up / scale, k_up / scale, J / scale
        if m < n_levels:
            J[m] = j_up
    return J / J[0]


def watson_sh(mu_cart, kappa, l_max=8):
    r"""Exact Tournier real SH coefficients of a Watson ODF.

    c_l^m = Y_l^m(mu) * r_l  with r_l = J_l(kappa)/J_0(kappa).  The l=0
    coefficient is exactly 1/(2 sqrt(pi)) for any kappa.

    Returns SH coefficients in Tournier (MRtrix) real ordering, legacy=False,
    shape ((l_max+1)(l_max+2)//2,).
    """
    # the basis is this package's own (dmipy_analytic.harmonics), pinned to dipy's non-legacy `tournier` by a test:
    # dipy is the oracle, never a dependency
    from .harmonics import real_sh

    mu_cart = np.asarray(mu_cart, dtype=np.float64)
    Y_mu = real_sh(l_max, (mu_cart / np.linalg.norm(mu_cart))[None, :])[0]
    r = watson_zonal_ratios(kappa, l_max)

    n_coef = (l_max + 1) * (l_max + 2) // 2
    r_per_coef = np.empty(n_coef)
    counter = 0
    for order in range(0, l_max + 1, 2):
        n_in_order = 2 * order + 1
        r_per_coef[counter:counter + n_in_order] = r[order // 2]
        counter += n_in_order

    return (Y_mu * r_per_coef).astype(np.float64)


# ------------------------------------------------------------------ Bingham
# Parameterisation: a frame and one concentration about each of its first two axes, so the pose axis is the frame's
# third column and larger concentrations are tighter. fit's `(mu, psi, kappa, beta)` maps in as kappa = k1,
# beta = k1 - k2, mu = the pose axis and mu_beta = the frame's second column.
def bingham_normalization(k1, k2):
    r"""Partition function of ``exp(-k1 (n.e1)^2 - k2 (n.e2)^2)`` over the sphere.

    Writing the exponent in the polar angle about the pose axis, the azimuthal integral is a
    modified Bessel function and what is left is a smooth one-dimensional integral, taken here on
    32 Gauss-Legendre nodes -- machine precision over any physical concentration.
    """
    special = need("scipy.special")                            # the special extra
    bessel_iv = special.iv
    k1, k2 = float(k1), float(k2)
    nodes, weights = leggauss(32)
    s2 = 1.0 - nodes ** 2                                   # sin^2 of the polar angle
    A = -(k1 + k2) / 2.0 * s2
    B = (k2 - k1) / 2.0 * s2
    return 2.0 * np.pi * float(np.dot(weights, np.exp(A) * bessel_iv(0, B)))


def bingham_canonical_sh(k1, k2, l_max=8):
    r"""Coefficients of the Bingham whose pose axis is ``z`` and whose concentrations are about
    ``x`` and ``y``: the canonical frame, before any rotation.

    The exponent is ``A(t) + B(t) cos(2 phi)`` with ``t`` the cosine of the polar angle, so the
    azimuthal integral closes analytically --- ``\int_0^{2\pi} e^{A + B\cos 2\phi}\cos(2q\phi)
    d\phi = 2\pi e^{A} I_q(B)``, and the odd and sine terms vanish --- leaving one Gauss-Legendre
    integral per coefficient. Only even ``l`` and even ``m >= 0`` survive, and ``c_0^0`` is exactly
    ``1/(2\sqrt\pi)``.
    """
    special = need("scipy.special")                            # the special extra
    bessel_iv = special.iv
    lpmv = special.lpmv
    k1, k2 = float(k1), float(k2)
    nodes, weights = leggauss(32)
    s2 = 1.0 - nodes ** 2
    A = -(k1 + k2) / 2.0 * s2
    B = (k2 - k1) / 2.0 * s2
    exp_A = np.exp(A)
    Z = 2.0 * np.pi * float(np.dot(weights, exp_A * bessel_iv(0, B)))

    n_coef = (l_max + 1) * (l_max + 2) // 2
    sh = np.zeros(n_coef)
    counter = 0
    for l in range(0, l_max + 1, 2):
        n_in_order = 2 * l + 1
        for m_block in range(n_in_order):
            m = m_block - l
            if m < 0 or m % 2 != 0:                         # sine terms and odd m are identically 0
                continue
            Iq = bessel_iv(m // 2, B)
            if m == 0:
                N_lm = math.sqrt((2 * l + 1) / (4.0 * math.pi))
            else:
                N_lm = math.sqrt(2.0 * (2 * l + 1) / (4.0 * math.pi)
                                 * math.factorial(l - m) / float(math.factorial(l + m)))
            sh[counter + m_block] = (N_lm * 2.0 * np.pi
                                     * float(np.dot(weights, exp_A * Iq * lpmv(m, l, nodes))) / Z)
        counter += n_in_order
    return sh


def bingham_sh(frame, kappa, l_max=8):
    r"""Coefficients of a Bingham with a stated frame: the canonical form rotated.

    ``frame`` is a rotation whose third column is the pose axis and whose first two columns carry
    the two concentrations ``kappa = (k1, k2)``. Equal concentrations give the Watson of that
    concentration, so this contains :func:`watson_sh` as a special case; the rotation uses the
    harmonic rotation blocks of :func:`dmipy_analytic.harmonics.wigner_blocks`.
    """
    from .harmonics import wigner_blocks

    R = np.asarray(frame, np.float64).reshape(3, 3)
    k1, k2 = (float(kappa[0]), float(kappa[1])) if np.ndim(kappa) else (float(kappa), float(kappa))
    c = bingham_canonical_sh(k1, k2, l_max)
    blocks = wigner_blocks(l_max, R[None])
    out, counter = np.zeros_like(c), 0
    for l in range(0, l_max + 1, 2):
        n_in_order = 2 * l + 1
        out[counter:counter + n_in_order] = blocks[l][0] @ c[counter:counter + n_in_order]
        counter += n_in_order
    return out
