"""The one-mode step of the Gaussian-phase signal of a gradient waveform held constant over its steps, defined once.

A mode with the memory ``exp(-rate |t - t'|)`` contributes ``int int G(t) G(t') exp(-rate |t - t'|) dt dt'`` to the
phase variance. The restricted cylinder and sphere sum this over the roots of their eigenvalue equation
(:func:`mode_integral`, every root, size and waveform at once); the harmonic well of :mod:`dmipy_analytic.confined` needs it with the prefactor ``D / rate`` down
to ``rate = 0``, where ``mode_integral`` cancels to nothing (:func:`memory_moments`, the same integral written without the
cancellation).

``G`` is constant within a step, and the integral is exact for that waveform whatever the step: a mode may decay many times
within one step, as every mode of a small pore does. The JAX twins of the cylinder and the sphere sum it the same way.
"""
import math

import numpy as np

SERIES_TERMS = 20
"""Terms of ``phi_3`` below ``z = 1``: the first one left out is ``1 / 23!``, 4e-23."""


def step_weights(z):
    r"""``phi_1 = (1 - e^{-z}) / z``, ``phi_2 = (1 - phi_1) / z`` and ``phi_3 = (1/2 - phi_2) / z`` of every ``z >= 0``, the averages over a step
    of length ``z`` that a decay ``e^{-z}`` leaves, without cancellation: below ``z = 1`` from the series of ``phi_3`` upwards,
    ``phi_3 = sum_k (-z)^k / (k + 3)!``; at ``z = 0`` they are ``1``, ``1/2`` and ``1/6``."""
    z = np.asarray(z, dtype=np.float64)
    small = z < 1.0
    near, far = np.where(small, z, 0.0), np.where(small, 1.0, z)
    phi_3 = np.zeros_like(near)
    for k in range(SERIES_TERMS - 1, -1, -1):
        phi_3 = 1.0 / math.factorial(k + 3) - near * phi_3
    phi_2 = 0.5 - near * phi_3
    phi_1 = np.where(small, 1.0 - near * phi_2, -np.expm1(-far) / far)
    phi_2 = np.where(small, phi_2, (1.0 - phi_1) / far)
    return phi_1, phi_2, np.where(small, phi_3, (0.5 - phi_2) / far)


def mode_integral(G, dt, rate):
    r"""``I = int int G(t) G(t') exp(-rate |t - t'|) dt dt'`` of waveforms held at ``G_i`` over step ``i``, exactly, for every waveform and
    rate at once: with ``z = rate tau`` a run of length ``tau`` with itself gives ``2 tau^2 phi_2(z)`` (:func:`step_weights`), and with all before it
    ``2 tau phi_1(z) M``, ``M`` their gradient decayed to its start, ``M <- M e^{-z} + G tau phi_1(z)``. Steps in which no waveform changes are
    one run, so a pulse pair costs four whatever its steps.

    Parameters
    ----------
    G : array_like, shape (..., n_t)
        The gradient over each step; the leading axes are waveforms.
    dt : float
        The length of a step, s.
    rate : array_like, shape () or (..., K)
        The decay rates of the modes, 1/s, the last axis; the leading axes broadcast against those of ``G``.

    Returns
    -------
    ndarray, shape (..., K), or without the last axis for one rate
        ``I`` in (G unit)^2 s^2. Loses all its digits as ``rate -> 0`` for a balanced waveform (it is then the
        difference of two equal numbers); use :func:`memory_moments` there.
    """
    G, rate = np.asarray(G, dtype=np.float64), np.asarray(rate, dtype=np.float64)
    rates = rate[None] if rate.ndim == 0 else rate
    flat = G.reshape(-1, G.shape[-1])
    starts = np.concatenate([[0], np.flatnonzero(np.any(flat[:, 1:] != flat[:, :-1], axis=0)) + 1])
    lengths = np.diff(np.append(starts, G.shape[-1]))
    runs = {}
    for n in set(lengths.tolist()):
        tau = n * dt
        phi_1, phi_2, _ = step_weights(rates * tau)
        runs[n] = np.exp(-rates * tau), tau * phi_1, tau ** 2 * phi_2
    memory = np.zeros(np.broadcast_shapes(G.shape[:-1] + (1,), rates.shape))
    total = np.zeros_like(memory)
    for start, n in zip(starts.tolist(), lengths.tolist()):
        decay, one, own = runs[n]
        g = G[..., start, None]
        total += g * (g * own + one * memory)
        memory *= decay
        memory += g * one
    total *= 2.0
    return total[..., 0] if rate.ndim == 0 else total


def memory_moments(G, dt, rate):
    r"""The two parts of ``int int G(t) G(t')^T exp(-rate |t - t'|)`` that stay finite as ``rate -> 0``:
    ``exp(-rate |s|) = 1 - rate psi(|s|)`` with ``psi(s) = (1 - exp(-rate s)) / rate``, so

    ``int int G G'^T exp(-rate |t - t'|) = M M^T - rate S``,  ``M = int G dt``,  ``S = int int G G'^T psi(|t - t'|)``.

    Exact for ``G`` held at ``G_i`` over step ``i``. With ``z = rate dt`` and the weights of :func:`step_weights`, a step with
    itself gives ``2 dt^3 phi_3(z)`` and two steps ``s`` apart ``dt^2 (dt phi_2 (1 + phi_1) + phi_1^2 psi((s - 1) dt))``;
    ``psi(s dt) = dt phi_1 + e^{-z} psi((s - 1) dt)`` gives the sum by a causal recursion with no cancellation. At
    ``rate = 0`` ``psi(s) = s`` (free diffusion), and small rates run smoothly into it.

    Parameters
    ----------
    G : array_like, shape (n_t,) or (n_t, c)
        The gradient over each step, T/m (any unit; ``M`` and ``S`` carry its square).
    dt : float
        The length of a step, s.
    rate : float
        The rate, 1/s, ``>= 0``.

    Returns
    -------
    M : ndarray, shape (c,)
        The zeroth moment ``dt sum_i G_i`` (G unit times s).
    S : ndarray, shape (c, c)
        ``int int G G'^T psi(|t - t'|)`` (G unit squared times s^3).
    """
    G = np.asarray(G, dtype=np.float64)
    if G.ndim == 1:
        G = G[:, None]
    z = rate * dt
    phi_1, phi_2, phi_3 = (float(weight) for weight in step_weights(z))
    decay_step = np.exp(-z)
    neighbour = phi_2 * (1.0 + phi_1)              # two steps that touch: the part of psi within the two
    n_t, c = G.shape
    W = np.zeros(c)                                # sum_{j<i} G_j psi((i - j - 1) dt) / dt
    running = np.zeros(c)                          # sum of the steps before i
    S = np.zeros((c, c))
    for i in range(n_t):
        S += np.outer(G[i], neighbour * running + phi_1 ** 2 * W)
        W = phi_1 * running + decay_step * W
        running = running + G[i]
    return G.sum(axis=0) * dt, dt ** 3 * (S + S.T + 2.0 * phi_3 * (G.T @ G))
