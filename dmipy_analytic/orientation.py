"""The Watson and Bingham orientation distributions in closed form: their normalisation and their exact coefficients
in the real spherical-harmonic basis of :mod:`dmipy_analytic.harmonics`.

**Watson.** For ``W(n; mu, kappa) ~ exp(kappa (n.mu)^2)`` the coefficients are

    c_l^m = Y_l^m(mu) * r_l(kappa),      r_l = J_l(kappa) / J_0(kappa),      J_l(kappa) = int_{-1}^{1} P_l(t) e^{kappa t^2} dt

with the zonal ratios ``r_l`` from a downward (Miller) recurrence (no quadrature, no hyp1f1 overflow; accurate to
rounding, in relative terms, for every ``l <= 48`` from ``kappa = 1e-8`` to 700), and the
saddle-point asymptote ``r_l ~ 1 - l(l+1) / (4 kappa)`` past ``kappa = 700``, where the recurrence would overflow
float64 (relative error ``O(1/kappa^2)``). Assumes ``kappa >= 0`` (a concentrated Watson; the girdle is not here).
Source: Kaden, Knosche and Anwander (2007), *Parametric spherical deconvolution*, NeuroImage 37:474-488.

**Bingham.** For ``exp(-k1 (n.e1)^2 - k2 (n.e2)^2)`` in a frame whose third column is the pose axis, the exponent is
``A(t) + B(t) cos(2 phi)`` in the polar cosine ``t`` about that axis, so the azimuthal integral closes in modified
Bessel functions, ``int_0^{2 pi} e^{A + B cos 2 phi} cos(2 q phi) dphi = 2 pi e^A I_q(B)``, and what is left is one
smooth integral in ``t``, taken on 32 Gauss-Legendre nodes: machine precision over any physical concentration. Equal
concentrations give the Watson of that concentration. Assumes ``k1, k2 >= 0`` (larger is tighter).

The forms need scipy's special functions (the ``special`` extra), imported inside them.
"""
import math

import numpy as np
from numpy.polynomial.legendre import leggauss

from ._extras import need

__all__ = ['watson_zonal_ratios', 'watson_sh', 'bingham_normalization', 'bingham_canonical_sh', 'bingham_sh']


# Above kappa = 100 l_top (l_top + 1) the fourth-order large-kappa series is more accurate than the recurrence: the
# series error is the fifth-order term, which falls like kappa^-5 (7.8e-16 relative at l_top = 48, kappa = 2.4e5, 5.4e-14
# at 1e5), while the recurrence's rounding error grows slowly with kappa (6e-14 at 2.4e5, 1.7e-13 at 1e6) and its cost
# like sqrt(kappa). Errors against the 50-digit quadrature of tests/data/watson_large_kappa.
_ASYMPTOTIC_KAPPA_PER_L = 100.0


def _large_kappa_ratios(kappa, n_levels):
    r"""``r_l`` for l = 0, 2, ... by the large-kappa series in ``1/kappa``, with ``L = l (l + 1)``:

    r_l = 1 - L/(4k) + L (L - 10)/(32 k^2) + (-13 L/16 + 19 L^2/192 - L^3/384)/k^3
          + (-391 L/128 + 205 L^2/512 - 23 L^3/1536 + L^4/6144)/k^4 + O(k^-5)

    The series follows from J_l = int_0^1 P_l(x) exp(kappa x^2) dx with x = 1 - u: P_l expanded in u, exp(kappa x^2)
    in powers of kappa u^2 against exp(-2 kappa u), integrated term by term (the coefficients were derived in exact
    rational arithmetic and agree with the 50-digit quadrature)."""
    L = np.array([2.0 * m * (2.0 * m + 1.0) for m in range(n_levels)])
    e = 1.0 / kappa
    return 1.0 + e * (-L / 4.0 + e * (L * (L - 10.0) / 32.0
                                      + e * (L * (-13.0 / 16.0 + L * (19.0 / 192.0 - L / 384.0))
                                             + e * L * (-391.0 / 128.0
                                                        + L * (205.0 / 512.0 + L * (-23.0 / 1536.0 + L / 6144.0))))))


def watson_zonal_ratios(kappa, l_max=8):
    r"""Zonal harmonic ratios r_l = J_l(kappa) / J_0(kappa) for even l, by a downward (Miller) recurrence.

    For a Watson ODF aligned on z the SH coefficients are
    c_l^0 = sqrt((2l+1)/(4 pi)) * r_l.  Only even orders are non-zero.

    The recurrence is rescaled as it runs, so it does not overflow at any concentration, and it holds about 1e-14
    relative accuracy (4e-15 or better up to kappa = 1e4, 6e-14 at the switch below; against 50-digit quadrature, l <= 48).
    Above ``kappa = 100 l_top (l_top + 1)`` (2.35e5 at l = 48) the large-kappa series in 1/kappa is used instead, to
    its fourth order (:func:`_large_kappa_ratios`), which is accurate to 1e-15 there and better beyond.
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
    if kappa > _ASYMPTOTIC_KAPPA_PER_L * l_top * (l_top + 1):
        return _large_kappa_ratios(kappa, n_levels)

    # Miller (downward) recurrence. The upward recurrence for J_l is unstable where r_l is the minimal solution
    # (high l, small kappa: it lost ~5e-3 at kappa = 1, l = 24); run downward, from a start `pad` levels above the
    # top level, the other solution decays and the ratios keep full relative accuracy. The pad grows like sqrt(kappa)
    # because the ratios stay near one over ~sqrt(kappa) levels. Rescaled on the way so nothing over- or underflows.
    top = n_levels - 1 + 30 + int(8.0 * np.sqrt(kappa))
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
