r"""Water held by a Hookean force: the signal of diffusion in a harmonic potential under any gradient waveform, its
closed forms for two and four rectangular pulses, and its average over the orientation of the confinement.

With a confinement tensor ``C``, a scalar diffusivity ``D`` and the rates ``Omega = D C`` (1/s), the paths are Gaussian
(an Ornstein-Uhlenbeck process in equilibrium), so the signal is exact in the Gaussian-phase form: in the frame of ``C``
each axis ``a`` has the position memory ``<x(0) x(t)> = (D / Omega_a) exp(-Omega_a |t|)`` and

``S = exp(-(gamma^2 / 2) sum_a int int G_a(t) G_a(t') (D / Omega_a) exp(-Omega_a |t - t'|) dt dt')``,

which is the same as the signal of Eqs. 3 to 5 of Yolcu et al. (2021), ``q(t) = int exp(-Omega (tau - t)) g(tau) dtau``.
It is the effective model of restricted diffusion at long gradients of Oezarslan et al. (2017). A rate of zero along an
axis is free diffusion along it, exactly: ``(D / Omega) exp(-Omega |t|) = D / Omega - D |t| + ...`` and the first term
drops out for a waveform with no net moment along the axis, leaving the free-diffusion exponent ``gamma^2 D b``.

Sources: Oezarslan E, Yolcu C, Herberthson M, Knutsson H, Westin C-F (2017), Front. Phys. 5:68,
doi:10.3389/fphy.2017.00068; Yolcu C, Herberthson M, Westin C-F, Oezarslan E (2021), in *Anisotropy Across Fields and
Scales*, Springer, doi:10.1007/978-3-030-56215-1_10, Eqs. 3 to 5 (the signal). The waveform form is the recursion of
:func:`dmipy_analytic.restricted.cylinder.gaussian_phase_waveform` with one mode in place of the sum over roots.

Units are SI throughout: gradients in T/m, times in s, ``D`` in m^2/s, rates in 1/s, ``gamma`` in rad/(s T).
The module needs numpy alone.
"""
from typing import NamedTuple

import numpy as np

from ._gaussian_phase import memory_moments
from .constants import GAMMA

__all__ = ["signal", "phase_tensors", "t_self", "t_cross", "pgse_signal", "dde_signal", "dde_tensors",
           "orientation_average", "dde_average", "Average", "UnbalancedWaveformError", "NotConvergedError",
           "BALANCE_RTOL"]

BALANCE_RTOL = 1e-9
"""A waveform along an axis of rate zero is balanced when ``|dt sum G| <= BALANCE_RTOL dt sum |G|``."""


class UnbalancedWaveformError(ValueError):
    """A waveform with a net moment along an axis of rate exactly zero: free diffusion has no finite position memory."""


class NotConvergedError(RuntimeError):
    """The direction average did not reach the wanted error within its limit."""


class Average(NamedTuple):
    """The direction average ``signal`` with the ``error`` stated for it (absolute), the ``method`` ("series" or
    "quadrature") and ``n``: the number of series terms, or the Gauss-Legendre nodes in ``cos(theta)`` per direction."""
    signal: float
    error: float
    method: str
    n: int


# ----------------------------------------------------------------------------------------------------------- waveform

def _rates(omega):
    omega = np.asarray(omega, dtype=np.float64)
    if omega.shape != (3,):
        raise ValueError(f"omega must hold the three rates (1/s) in the frame of the confinement tensor, "
                         f"shape (3,), not {omega.shape}")
    if not np.all(np.isfinite(omega)) or np.any(omega < 0):
        raise ValueError(f"the rates must be finite and >= 0 (a rate of 0 is free diffusion), got {omega}")
    return omega


def _axis_tensor(G, dt, D, rate, axis_name):
    """``int int G G'^T (D / rate) exp(-rate |t - t'|)`` of the waveform ``G`` (n_t, c), shape (c, c)."""
    M, S = memory_moments(G, dt, rate)
    if rate == 0.0:
        scale = dt * np.abs(G).sum(axis=0).max()
        if np.abs(M).max() > BALANCE_RTOL * scale:
            raise UnbalancedWaveformError(
                f"the waveform has a net moment {np.abs(M).max():.3g} T s/m along axis {axis_name}, whose rate is 0 "
                f"(free diffusion): water that is free along an axis has no finite position memory, so the signal "
                f"of an unbalanced waveform has no limit in this model. Balance the waveform or give a rate > 0.")
        return -D * S
    return D * (np.outer(M, M) / rate - S)


def _checked(G, dt, D, columns):
    G = np.asarray(G, dtype=np.float64)
    if G.ndim != 2 or G.shape[1] != columns or G.shape[0] < 1:
        raise ValueError(f"G must have shape (n_t, {columns}) in T/m, got {G.shape}")
    if not np.all(np.isfinite(G)):
        raise ValueError("G holds a value that is not finite")
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be a finite number > 0 (s), got {dt}")
    if not (np.isfinite(D) and D >= 0):
        raise ValueError(f"D must be a finite number >= 0 (m^2/s), got {D}")
    return G


def signal(G, dt, D, omega, gamma=GAMMA):
    r"""The signal of water in a harmonic potential under the sampled gradient waveform ``G``.

    ``S = exp(-(gamma^2 / 2) sum_a int int G_a(t) G_a(t') (D / Omega_a) exp(-Omega_a |t - t'|) dt dt')`` over the
    three axes ``a`` of the confinement tensor (Yolcu et al. 2021, doi:10.1007/978-3-030-56215-1_10, Eqs. 3 to 5).

    Parameters
    ----------
    G : array_like, shape (n_t, 3)
        The gradient at the samples, T/m, in the frame of the confinement tensor.
    dt : float
        The sampling interval, s.
    D : float
        The diffusivity, m^2/s.
    omega : array_like, shape (3,)
        The rates ``Omega = D C`` along the three axes, 1/s; each ``>= 0``.
    gamma : float
        The gyromagnetic ratio, rad/(s T).

    Returns
    -------
    float
        The signal, in ``[0, 1]``.

    A rate of exactly zero along an axis is free diffusion along it, with no division by zero, and small rates run
    smoothly into it (the sums are rearranged around ``expm1``, see :func:`dmipy_analytic._gaussian_phase.memory_moments`).
    A waveform with a net moment along an axis of rate exactly zero is refused with
    :class:`UnbalancedWaveformError`: its exponent ``(D / Omega) (int G)^2`` diverges as ``Omega -> 0`` (the position
    memory of free water has no finite variance), and this model has no other limit for it. The integral is the
    sample sum of the causal recursion of :func:`dmipy_analytic.restricted.cylinder.gaussian_phase_waveform` (the
    kernel taken at the samples, the diagonal counted once): for a waveform of pulses that start and end on sample
    edges its error falls as ``dt^2``.
    """
    G = _checked(G, dt, D, 3)
    omega = _rates(omega)
    exponent = 0.0
    for a in range(3):
        exponent += _axis_tensor(G[:, a:a + 1], dt, D, omega[a], a)[0, 0]
    return float(np.exp(-0.5 * gamma ** 2 * exponent))


def phase_tensors(G, dt, D, omega):
    r"""The three phase tensors ``Gamma_a = int int G(t) G(t')^T (D / Omega_a) exp(-Omega_a |t - t'|) dt dt'``, one
    per axis ``a`` of the confinement tensor, of a waveform given in the FIXED (laboratory) frame.

    Parameters
    ----------
    G : array_like, shape (n_t, 3)
        The gradient, T/m, in the laboratory frame.
    dt : float
        The sampling interval, s.
    D : float
        The diffusivity, m^2/s.
    omega : array_like, shape (3,)
        The rates along the three axes of the confinement tensor, 1/s, each ``>= 0``; the same refusal of an
        unbalanced waveform along a rate of exactly 0 as in :func:`signal`.

    Returns
    -------
    ndarray, shape (3, 3, 3)
        ``Gamma[a]``, a symmetric 3 x 3 matrix in T^2 s^2: the exponent is ``(gamma^2 / 2) sum_a r_a^T Gamma_a r_a``
        for a confinement frame whose axes are the unit vectors ``r_a`` in the laboratory frame.
    """
    G = _checked(G, dt, D, 3)
    omega = _rates(omega)
    return np.array([_axis_tensor(G, dt, D, omega[a], a) for a in range(3)])


# --------------------------------------------------------------------------------------- rectangular pulses, closed

def _psi2(tau, omega):
    """The second antiderivative of ``psi(s) = (1 - exp(-omega s)) / omega`` from 0, ``tau^3 sum_k (-x)^k / (k+3)!``
    with ``x = omega tau``; the series below ``x = 1`` and the closed form above (no cancellation either side)."""
    tau = np.abs(np.asarray(tau, dtype=np.float64))
    x = omega * tau
    small = x < 1.0
    series = np.zeros(np.broadcast(x, tau).shape)
    term = np.ones_like(series) / 6.0
    xs = np.where(small, x, 0.0)
    for k in range(30):
        series = series + term
        term = -term * xs / (k + 4)
    xl = np.where(small, 1.0, x)
    direct = (xl * xl / 2.0 - xl + 1.0 - np.exp(-xl)) / xl ** 3
    return tau ** 3 * np.where(small, series, direct)


def _rect(a1, b1, a2, b2, omega):
    """``int_{a1}^{b1} int_{a2}^{b2} psi(|t - t'|) dt dt'``, for the unit pulses ``[a1, b1]`` and ``[a2, b2]``."""
    return (-_psi2(b1 - b2, omega) + _psi2(a1 - b2, omega) + _psi2(b1 - a2, omega) - _psi2(a1 - a2, omega))


def _pair(start, delta, Delta):
    return [(start, start + delta, 1.0), (start + Delta, start + Delta + delta, -1.0)]


def _double(first, second, D, omega):
    """``-D sum_ij s_i s_j int int psi`` of two balanced pulse trains: their ``int int s s' (D / omega) exp(...)``."""
    omega = np.asarray(omega, dtype=np.float64)
    total = np.zeros(omega.shape)
    for a1, b1, s1 in first:
        for a2, b2, s2 in second:
            total = total + s1 * s2 * _rect(a1, b1, a2, b2, omega)
    return -D * total


def t_self(delta, Delta, D, omega):
    r"""``T_o``: the double integral ``int int s(t) s(t') (D / Omega) exp(-Omega |t - t'|) dt dt'`` of one pair of
    rectangular pulses of unit height, ``s = +1`` on ``[0, delta]`` and ``-1`` on ``[Delta, Delta + delta]``
    (the pulsed-gradient pair of Eq. 6 of Yolcu et al. 2021, doi:10.1007/978-3-030-56215-1_10), in m^2 s^2 per
    unit (T/m)^2: a pair of height ``G`` along an axis of rate ``Omega`` has the exponent ``(gamma G)^2 T_o / 2``.

    Parameters
    ----------
    delta, Delta : float
        The pulse duration and the start-to-start separation, s.
    D : float
        The diffusivity, m^2/s.
    omega : array_like
        The rate(s), 1/s, ``>= 0``; any shape. ``Omega = 0`` gives ``2 D delta^2 (Delta - delta / 3)`` (free diffusion:
        the exponent ``gamma^2 G^2 D delta^2 (Delta - delta / 3)``), and small rates run into it without a threshold.

    The kernel is written as ``D / Omega - D psi`` with ``psi`` integrated twice in closed form; the pair has no net
    moment, so only the ``psi`` part is left. Absolute accuracy: rounding at the size of the largest
    ``tau^2 / Omega`` term (``tau`` the largest separation).
    """
    return _double(_pair(0.0, delta, Delta), _pair(0.0, delta, Delta), D, omega)


def t_cross(delta, Delta, tm, D, omega):
    r"""``T_x``: the double integral ``int int s_1(t) s_2(t') (D / Omega) exp(-Omega |t - t'|) dt dt'`` of the two
    pairs of unit pulses of a double encoding, in m^2 s^2 per unit (T/m)^2. Pair 1 is ``+1`` on ``[0, delta]`` and
    ``-1`` on ``[Delta, Delta + delta]``; pair 2 starts at ``Delta + tm`` and is applied with the order of signs
    reversed, ``-1`` on ``[Delta + tm, Delta + tm + delta]`` and ``+1`` on ``[2 Delta + tm, 2 Delta + tm + delta]``.

    The mixing time and the signs are those of Yolcu et al. (2021), doi:10.1007/978-3-030-56215-1_10 (free at
    https://arxiv.org/pdf/1912.12760), section II and Fig. 2: ``tm`` is "the time between the leading edges of the second
    pulse of the first pair and the first pulse of the second pair" (``tm = delta`` is no gap), and the pairs have the
    "magnitudes g1 and -g2; the minus sign is customary". For ``(+, -)`` in both pairs use ``-T_x``.

    Parameters
    ----------
    delta, Delta : float
        The pulse duration and the start-to-start separation within a pair, s.
    tm : float
        The mixing time as above, s; ``tm >= delta`` (the pulses may not overlap).
    D : float
        The diffusivity, m^2/s.
    omega : array_like
        The rate(s), 1/s, ``>= 0``; at ``Omega = 0`` the cross term is 0 to rounding (free water has no memory
        between balanced pairs).

    See :func:`t_self`. Pairs of height ``G`` along the directions ``n_1`` and ``n_2`` have the exponent
    ``(gamma G)^2 / 2 sum_a [(n_1a^2 + n_2a^2) T_o(Omega_a) + 2 n_1a n_2a T_x(Omega_a)]``. The article's
    tensors (Eqs. 6, 7a, 7b) are half of these, ``T_o / 2`` and ``T_x / 2``: it takes ``gamma`` into the gradient and has no
    half in the exponent.
    """
    if tm < delta:
        raise ValueError(f"the mixing time {tm} (start of the last pulse of pair 1 to start of pair 2) must be >= "
                         f"delta = {delta}, or the pulses overlap")
    second = [(a, b, -s) for a, b, s in _pair(Delta + tm, delta, Delta)]
    return _double(_pair(0.0, delta, Delta), second, D, omega)


def pgse_signal(G, delta, Delta, D, omega, direction, gamma=GAMMA):
    r"""The signal of one pair of rectangular pulses (two pulses, Eq. 6) of height ``G`` T/m along the unit vector
    ``direction`` given in the frame of the confinement tensor: ``exp(-(gamma G)^2 / 2 sum_a n_a^2 T_o(Omega_a))``.
    Held against :func:`signal` on sampled pulses. ``omega`` shape (3,), 1/s; the rest as :func:`t_self`."""
    n = _unit(direction)
    omega = _rates(omega)
    return float(np.exp(-0.5 * (gamma * G) ** 2 * np.sum(n ** 2 * t_self(delta, Delta, D, omega))))


def dde_signal(G, delta, Delta, tm, D, omega, n1, n2, gamma=GAMMA):
    r"""The signal of four rectangular pulses (two pairs at mixing time ``tm``, Eqs. 7a and 7b) of height ``G`` T/m,
    the pairs along the unit vectors ``n1`` and ``n2`` in the frame of the confinement tensor:
    ``exp(-(gamma G)^2 / 2 sum_a [(n1_a^2 + n2_a^2) T_o(Omega_a) + 2 n1_a n2_a T_x(Omega_a)])``. See :func:`t_cross`
    for the convention of ``tm``. ``omega`` shape (3,), 1/s."""
    n1, n2, omega = _unit(n1), _unit(n2), _rates(omega)
    to, tx = t_self(delta, Delta, D, omega), t_cross(delta, Delta, tm, D, omega)
    return float(np.exp(-0.5 * (gamma * G) ** 2 * np.sum((n1 ** 2 + n2 ** 2) * to + 2.0 * n1 * n2 * tx)))


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (3,) or not np.isclose(np.linalg.norm(v), 1.0, rtol=0, atol=1e-12):
        raise ValueError(f"a direction must be a unit vector of shape (3,), got {v}")
    return v


def dde_tensors(G, delta, Delta, tm, D, omega, angle):
    r"""The phase tensors of two pairs of pulses (see :func:`phase_tensors`) in the laboratory frame, in closed form:
    pair 1 along ``(1, 0, 0)``, pair 2 at the angle ``angle`` (rad) from it in the xy plane. ``Gamma_a = G^2
    [T_o(Omega_a) (n1 n1^T + n2 n2^T) + T_x(Omega_a) (n1 n2^T + n2 n1^T)]``, shape (3, 3, 3), T^2 s^2."""
    omega = _rates(omega)
    n1 = np.array([1.0, 0.0, 0.0])
    n2 = np.array([np.cos(angle), np.sin(angle), 0.0])
    to, tx = t_self(delta, Delta, D, omega), t_cross(delta, Delta, tm, D, omega)
    return np.array([G ** 2 * (to[a] * (np.outer(n1, n1) + np.outer(n2, n2)) + tx[a] * (np.outer(n1, n2) +
                                                                                      np.outer(n2, n1)))
                     for a in range(3)])


# ------------------------------------------------------------------------------------------------ direction average

_SERIES_LIMIT = 25.0
_SERIES_TERMS = 160


def _double_factorial_ratio(K):
    """``u_a = (2a - 1)!! / a! = binom(2a, a) / 2^a`` for a = 0..K, and ``1 / (2n + 1)!!`` for n = 0..K."""
    u = np.ones(K + 1)
    inv = np.ones(K + 1)
    for a in range(1, K + 1):
        u[a] = u[a - 1] * (2 * a - 1) / a
        inv[a] = inv[a - 1] / (2 * a + 1)
    return u, inv


def _series(N, tol):
    """``<exp(-z^T N z)>`` over the unit sphere by the power series in the eigenvalues of ``N`` (moments of the
    sphere ``<z1^2a z2^2b z3^2c> = (2a-1)!!(2b-1)!!(2c-1)!! / (2(a+b+c)+1)!!``), with a stated error: the tail
    after ``K`` terms is bounded by ``rho^(K+1) / (K+1)! / (1 - rho / (K+2))`` (``rho`` the largest ``|eigenvalue|``,
    every order-n term being at most ``rho^n / n!``) plus ``4 eps`` times the sum of the absolute terms, the rounding."""
    lam = np.linalg.eigvalsh(0.5 * (N + N.T))
    rho = float(np.abs(lam).max())
    if rho > _SERIES_LIMIT:
        raise NotConvergedError(f"the series loses its digits to cancellation for rho = {rho:.3g} > {_SERIES_LIMIT:g}; "
                                f"use the quadrature")
    u, inv = _double_factorial_ratio(_SERIES_TERMS)
    for K in range(1, _SERIES_TERMS + 1):
        tail = 0.0 if rho == 0 else _tail(rho, K)
        if tail <= 0.25 * tol or K == _SERIES_TERMS:
            break
    power = np.arange(K + 1)
    parts = [u[:K + 1] * (-l) ** power for l in lam]
    coeffs = np.convolve(np.convolve(parts[0], parts[1])[:K + 1], parts[2])[:K + 1]
    absparts = [u[:K + 1] * abs(l) ** power for l in lam]
    abscoeffs = np.convolve(np.convolve(absparts[0], absparts[1])[:K + 1], absparts[2])[:K + 1]
    value = float(np.sum(coeffs * inv[:K + 1]))
    error = tail + 4.0 * np.finfo(float).eps * float(np.sum(abscoeffs * inv[:K + 1]))
    return value, error, K


def _tail(rho, K):
    """A bound on ``sum_{n > K} rho^n / n!`` for ``K + 2 > rho``."""
    if K + 2 <= rho:
        return np.inf
    log_term = (K + 1) * np.log(rho) - np.sum(np.log(np.arange(1, K + 2)))
    return float(np.exp(log_term) / (1.0 - rho / (K + 2)))


def _sphere_mean(N, n):
    """``<exp(-z^T N z)>`` by Gauss-Legendre in ``cos(theta)`` (``n`` nodes) and the trapezoid rule in ``phi``
    (``2 n`` nodes, exact for the periodic part)."""
    x, w = np.polynomial.legendre.leggauss(n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    s = np.sqrt(1.0 - x ** 2)
    z = np.stack(np.broadcast_arrays(s[:, None] * np.cos(phi)[None, :], s[:, None] * np.sin(phi)[None, :],
                                     x[:, None]), axis=-1)
    q = np.einsum("...i,ij,...j->...", z, 0.5 * (N + N.T), z)
    return float(np.sum(w[:, None] * np.exp(-q)) / (2.0 * 2 * n))


def _so3_mean(Gamma, half_gamma2, n):
    """The mean of ``exp(-(gamma^2/2) sum_a r_a^T Gamma_a r_a)`` over all rotations (Euler ``z y z``: Gauss-Legendre in
    ``cos(beta)`` with ``n`` nodes, the trapezoid rule in the two periodic angles with ``2 n`` nodes each)."""
    x, w = np.polynomial.legendre.leggauss(n)
    ang = (np.arange(2 * n) + 0.5) * np.pi / n

    def rz(t):
        c, s = np.cos(t), np.sin(t)
        out = np.zeros(np.shape(t) + (3, 3))
        out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1], out[..., 2, 2] = c, -s, s, c, 1.0
        return out

    sb = np.sqrt(1.0 - x ** 2)
    ry = np.zeros((n, 3, 3))
    ry[:, 0, 0], ry[:, 0, 2], ry[:, 1, 1], ry[:, 2, 0], ry[:, 2, 2] = x, sb, 1.0, -sb, x
    R = np.einsum("aij,bjk,gkl->abgil", rz(ang), ry, rz(ang))           # columns: the confinement axes in the lab
    exponent = 0.0
    for a in range(3):
        v = R[..., :, a]
        exponent = exponent + np.einsum("...i,ij,...j->...", v, 0.5 * (Gamma[a] + Gamma[a].T), v)
    return float(np.sum(w[None, :, None] * np.exp(-half_gamma2 * exponent)) / (2.0 * n) ** 2 / 2.0)


def orientation_average(tensors, method="auto", tol=1e-8, gamma=GAMMA, n_max=64):
    r"""The signal averaged over all orientations of the confinement tensor (uniform on the rotations) for a waveform
    whose phase tensors ``Gamma_a`` (shape (3, 3, 3), :func:`phase_tensors` or :func:`dde_tensors`) are given in the
    laboratory frame: ``< exp(-(gamma^2 / 2) sum_a r_a^T Gamma_a r_a) >`` over frames ``r_a``.

    Parameters
    ----------
    tensors : array_like, shape (3, 3, 3)
        ``Gamma_a``, the phase tensor of each axis of the confinement tensor.
    method : {"auto", "series", "quadrature"}
        ``"series"`` (axisymmetric confinement only, ``Gamma_0 == Gamma_1``): with ``N = (gamma^2/2)(Gamma_2 -
        Gamma_0)`` the average is ``exp(-(gamma^2/2) tr Gamma_0) <exp(-z^T N z)>`` over the unit sphere, a power
        series in the eigenvalues of ``N`` with a stated tail bound and rounding. This is a series of my own
        derivation from the moments of the sphere, not Eq. 25 of Yolcu et al. 2021. ``"quadrature"``: the
        Gauss-Legendre rule in ``cos(theta)`` and the trapezoid rule in the angles, on the sphere for an axisymmetric
        tensor and on the rotations for three different rates (then the only route); the error is the change on
        doubling the nodes (``n`` is the number of Gauss-Legendre nodes, 8, 16, ... up to ``n_max``). ``"auto"``: the
        series when it states an error within ``tol``, else the quadrature.
    tol : float
        The wanted absolute error.
    gamma : float
        The gyromagnetic ratio, rad/(s T).
    n_max : int
        The most Gauss-Legendre nodes of the quadrature.

    Returns
    -------
    Average
        ``signal``, its stated absolute ``error`` and how it was made. A series that cannot state ``error <= tol``
        and a quadrature that does not reach it by ``n_max`` raise :class:`NotConvergedError`.
    """
    Gamma = np.asarray(tensors, dtype=np.float64)
    if Gamma.shape != (3, 3, 3) or not np.all(np.isfinite(Gamma)):
        raise ValueError(f"tensors must be finite with shape (3, 3, 3), got {Gamma.shape}")
    if method not in ("auto", "series", "quadrature"):
        raise ValueError(f"method must be 'auto', 'series' or 'quadrature', not {method!r}")
    half = 0.5 * gamma ** 2
    axisym = bool(np.array_equal(Gamma[0], Gamma[1]))
    if method == "series" and not axisym:
        raise ValueError("the series needs an axisymmetric tensor (equal rates along the first two axes); "
                         "use the quadrature for three different rates")
    if axisym and method in ("auto", "series"):
        N = half * (Gamma[2] - Gamma[0])
        prefactor = np.exp(-half * np.trace(Gamma[0]))
        try:
            value, error, K = _series(N, tol / max(prefactor, 1e-300))
            if error * prefactor <= tol:
                return Average(float(prefactor * value), float(prefactor * error), "series", K)
            if method == "series":
                raise NotConvergedError(f"the series states an error {error * prefactor:.3g} > tol {tol:g}")
        except NotConvergedError:
            if method == "series":
                raise
    if axisym:
        N = half * (Gamma[2] - Gamma[0])
        prefactor = float(np.exp(-half * np.trace(Gamma[0])))
        mean = lambda n: prefactor * _sphere_mean(N, n)               # noqa: E731
    else:
        mean = lambda n: _so3_mean(Gamma, half, n)                     # noqa: E731
    n, coarse = 8, mean(8)
    while True:
        n *= 2
        fine = mean(n)
        if abs(fine - coarse) <= tol:
            return Average(fine, abs(fine - coarse), "quadrature", n)
        if n >= n_max:
            raise NotConvergedError(f"the quadrature changed by {abs(fine - coarse):.3g} (> {tol:g}) at n = {n}")
        coarse = fine


def dde_average(G, delta, Delta, tm, D, omega, angle, method="auto", tol=1e-8, gamma=GAMMA):
    r"""The two-pairs-of-pulses signal (:func:`dde_signal`) averaged over all orientations of the confinement tensor,
    for the fixed ``angle`` (rad) between the two pairs: closed-form phase tensors (:func:`dde_tensors`) into
    :func:`orientation_average`. Returns an :class:`Average`."""
    return orientation_average(dde_tensors(G, delta, Delta, tm, D, omega, angle), method=method, tol=tol, gamma=gamma)
