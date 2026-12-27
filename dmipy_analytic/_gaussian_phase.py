"""The one-mode step of the Gaussian-phase signal of a sampled gradient waveform, defined once.

A mode with the memory ``exp(-rate |t - t'|)`` contributes ``int int G(t) G(t') exp(-rate |t - t'|) dt dt'`` to the
phase variance. The restricted cylinder and sphere sum this over the roots of their eigenvalue equation
(:func:`mode_integral`, the causal recursion, unchanged); the harmonic well of :mod:`dmipy_analytic.confined` needs
it with the prefactor ``D / rate`` down to ``rate = 0``, where ``mode_integral`` cancels to nothing
(:func:`memory_moments`, the same discretisation written without the cancellation). The two agree to rounding wherever
both are accurate, which the tests hold.
"""
import numpy as np


def mode_integral(G, dt, rate):
    r"""``I = int int G(t) G(t') exp(-rate |t - t'|) dt dt'`` of one waveform sampled every ``dt`` seconds, by the
    causal recursion ``H_i = H_{i-1} e^{-rate dt} + G_i dt`` with the diagonal counted once,
    ``I = 2 sum_i G_i dt H_i - dt^2 sum_i G_i^2``.

    Parameters
    ----------
    G : ndarray, shape (n_t,), float64, contiguous
        The gradient samples (the dot products below depend on the layout, so callers pass a contiguous copy).
    dt : float
        The sampling interval, s.
    rate : float
        The decay rate of the mode, 1/s.

    Returns
    -------
    float
        ``I`` in (G unit)^2 s^2. Loses all its digits as ``rate -> 0`` for a balanced waveform (it is then the
        difference of two equal numbers); use :func:`memory_moments` there.
    """
    n_t = len(G)
    decay_step = np.exp(-rate * dt)
    H = np.zeros(n_t, dtype=np.float64)
    H[0] = G[0] * dt
    for i in range(1, n_t):
        H[i] = H[i - 1] * decay_step + G[i] * dt
    return 2.0 * np.dot(G * dt, H) - np.dot(G, G) * dt ** 2


def memory_moments(G, dt, rate):
    r"""The two parts of ``int int G(t) G(t')^T exp(-rate |t - t'|)`` that stay finite as ``rate -> 0``:
    ``exp(-rate |s|) = 1 - rate psi(|s|)`` with ``psi(s) = (1 - exp(-rate s)) / rate``, so

    ``int int G G'^T exp(-rate |t - t'|) = M M^T - rate S``,  ``M = int G dt``,  ``S = int int G G'^T psi(|t - t'|)``.

    On the sample grid ``psi(k dt) = eps + e^{-rate dt} psi((k-1) dt)`` with ``eps = dt (1 - e^{-rate dt}) /
    (rate dt)`` evaluated by ``expm1``, which gives ``S`` by a causal recursion with no cancellation: at ``rate = 0``
    ``psi(s) = s`` exactly (free diffusion) and for small ``rate`` it runs smoothly into it. It is the discretisation
    of :func:`mode_integral` (the same sums, the diagonal counted once), rearranged.

    Parameters
    ----------
    G : array_like, shape (n_t,) or (n_t, c)
        The gradient samples, T/m (any unit; ``M`` and ``S`` carry its square).
    dt : float
        The sampling interval, s.
    rate : float
        The rate, 1/s, ``>= 0``.

    Returns
    -------
    M : ndarray, shape (c,)
        The zeroth moment ``dt sum_i G_i`` (G unit times s).
    S : ndarray, shape (c, c)
        ``dt^2 sum_{i != j} G_i G_j^T psi(|i - j| dt)`` (G unit squared times s^3).
    """
    G = np.asarray(G, dtype=np.float64)
    if G.ndim == 1:
        G = G[:, None]
    x = rate * dt
    eps = dt if x == 0.0 else dt * (-np.expm1(-x)) / x
    decay_step = np.exp(-x)
    n_t, c = G.shape
    W = np.zeros(c)
    running = np.zeros(c)                          # sum of the samples before i
    S = np.zeros((c, c))
    for i in range(n_t):
        W = eps * running + decay_step * W         # W_i = sum_{j<i} G_j psi((i - j) dt) / dt-free form
        S += np.outer(G[i], W)
        running = running + G[i]
    return G.sum(axis=0) * dt, dt ** 2 * (S + S.T)
