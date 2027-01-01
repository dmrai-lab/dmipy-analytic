"""A gradient that turns, the long way round: the completed bases of the cylinder and the ball with their position matrices, and one dense
exponential a run. What :mod:`dmipy_analytic.restricted._shared_steps` is held to."""
import numpy as np
from scipy.linalg import expm

from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.matrix_method import MatrixPore, _runs


def cylinder_basis(pore, n_modes):
    """The cylinder's completed basis: ``(lam, B, rot)`` with ``B`` the position matrix along the first gradient axis
    and ``rot(psi)`` the rotation of the mode space (``J_m cos(m theta)`` and ``J_m sin(m theta)`` turned by
    ``m psi``)."""
    m_max, n_max = n_modes
    m = np.repeat(np.arange(m_max + 1), n_max)                  # the angular order of each cosine state
    sin = np.flatnonzero(m >= 1)                                # the sine partners: every state but those of m = 0
    n_c, n_s = len(m), len(sin)
    lam = np.concatenate([pore.lam, pore.lam[sin]])
    B = np.zeros((n_c + n_s, n_c + n_s))
    B[:n_c, :n_c] = pore.B                                      # x = r cos(theta) among the cosines
    B[n_c:, n_c:] = pore.B[np.ix_(sin, sin)]                    # and among the sines: the same, but for m = 0

    def rot(psi):
        c, s = np.cos(m * psi), np.sin(m * psi)
        R = np.zeros_like(B)
        R[np.arange(n_c), np.arange(n_c)] = c
        R[n_c + np.arange(n_s), n_c + np.arange(n_s)] = c[sin]
        R[n_c + np.arange(n_s), sin] = s[sin]                   # cos -> sin
        R[sin, n_c + np.arange(n_s)] = -s[sin]
        return R

    return lam, B, rot


def sphere_basis(pore, n_modes):
    """The ball's completed basis ``(l, n, m)`` (``m = -l .. l``, ordered by ``l``, ``n``, ``m``; the ground mode
    first): ``(lam, B, rot)``, ``B`` the position matrix along ``z`` and ``rot(psi)`` the rotation about ``y`` by ``psi``
    (the Wigner matrices ``exp(-i psi J_y)``, real)."""
    l_max, n_max = n_modes
    ls = np.repeat(np.arange(l_max + 1), n_max)                 # the (l, n) state of the plain basis, l-major
    ns = np.tile(np.arange(n_max), l_max + 1)
    # sphere_neumann_roots(0, n) holds the constant mode at 0: the plain basis's first state is (0, 0)
    index = {}
    lam: list[float] = []
    for s, (l, n) in enumerate(zip(ls, ns)):
        for m in range(-l, l + 1):
            index[(l, n, m)] = len(lam)
            lam.append(pore.lam[s])
    N = len(lam)
    B = np.zeros((N, N))
    plain = {(l, n): s for s, (l, n) in enumerate(zip(ls, ns))}
    for (l, n, m), i in index.items():
        for n2 in range(n_max):
            j = index.get((l + 1, n2, m))
            if j is None:
                continue
            b = pore.B[plain[(l, n)], plain[(l + 1, n2)]] * np.sqrt((l + 1.0) ** 2 - m ** 2) / (l + 1.0)
            B[i, j] = B[j, i] = b
    # the (l, n) blocks of the rotation
    jy = {}
    for l in range(l_max + 1):
        mm = np.arange(-l, l + 1)
        up = np.sqrt(l * (l + 1.0) - mm[:-1] * (mm[:-1] + 1.0))
        jp = np.diag(up, -1)                                    # J_+ |m> = sqrt(l(l+1) - m(m+1)) |m+1>
        jy[l] = (jp - jp.T) / (2j)
    evals = {l: np.linalg.eigh(jy[l]) for l in jy}
    starts = {}
    for (l, n, m), i in index.items():
        if m == -l:
            starts[(l, n)] = i

    def rot(psi):
        R = np.zeros((N, N))
        for (l, n), i in starts.items():
            w, V = evals[l]
            d = (V * np.exp(-1j * psi * w)) @ V.conj().T
            R[i:i + 2 * l + 1, i:i + 2 * l + 1] = d.real
        return R

    return np.asarray(lam), B, rot


def sphere_axes(pore, n_modes):
    """The completed sphere basis and its three Cartesian position matrices."""
    lam, Z, rotate_y = sphere_basis(pore, n_modes)
    R = rotate_y(np.pi / 2)
    X = R @ Z @ R.T
    l_max, n_radial = n_modes
    m = np.concatenate([np.tile(np.arange(-l, l + 1), n_radial) for l in range(l_max + 1)])
    phase = np.exp(-0.5j * np.pi * m)
    Y = phase[:, None] * X * phase.conj()[None, :]
    return lam, np.stack([X, Y, Z])


def echo(shape, modes, g, dt, D, size):
    """The echo of one waveform ``g`` (steps, 2 or 3 axes)."""
    pore = MatrixPore(shape, size, 1.0, n_modes=modes)
    if shape == "sphere":
        lam, axes = sphere_axes(pore, modes)
    else:
        lam, X, turn = cylinder_basis(pore, modes)
        R = turn(np.pi / 2)
        axes = np.stack([X, R @ X @ R.T])
    state = np.zeros(len(lam), complex)
    state[0] = 1.0
    for amp, ns in _runs(g):
        state = expm(-ns * dt * (D * np.diag(lam) + 1j * GAMMA * np.tensordot(amp, axes, 1))) @ state
    return state[0]
