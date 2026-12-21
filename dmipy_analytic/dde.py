"""The signal of a double diffusion encoding (DDE) experiment as a function of the angle ``psi`` between its two
encoding blocks: the Gaussian compartments through the summed b-tensor, restricted pores through the eigenmode (matrix)
propagation of :mod:`dmipy_analytic.restricted.matrix_method`.

**The experiment.** Two blocks, each a rectangular pulsed-gradient pair of amplitude ``g`` (T/m), lobe duration ``delta``
and lobe separation ``Delta`` (start to start), the lobes of a block of opposite effective sign (the 180 of the spin echo
folded in), separated by the mixing time ``tm`` (the time from the end of the second lobe of block 1 to the start of the
first lobe of block 2, no gradient). Block 1 is along ``n1``; block 2 along ``n2``, ``n1`` turned by ``psi`` about
``plane_normal``. ``second_block_sign`` is ``+1`` when block 2 is played as block 1 (``+g`` then ``-g``) and ``-1`` when
it is reversed: the effective polarity of a sequence with one 180 per block is ``-1`` (the second block's first lobe
follows one 180 already). It does not enter the Gaussian forms and does enter a restricted pore's signal.

**Gaussian compartments** (:func:`dde_btensor`, :func:`gaussian_dde`). Each block's q-area ``gamma int g dt`` is zero,
so the dephasing ``F(t) = gamma int_0^t g`` of the two blocks has disjoint supports and the b-tensor
``B = int F F^T dt`` has no cross term: ``B(psi) = b (n1 n1^T + n2 n2^T)`` with
``b = gamma^2 g^2 delta^2 (Delta - delta/3)`` (Stejskal and Tanner 1965), exactly, for any ``tm``, and the signal is
``exp(-<B(psi), D>)`` (:func:`dmipy_analytic.gaussian.tensor_btensor`). A Gaussian compartment therefore does not depend on
``tm``.

**Restricted pores** (:func:`restricted_dde`). The cylinder (gradients in its cross-section) and the sphere. The signal is
the ground-mode entry of the ordered product of the propagators of the waveform, evaluated by the primitive
:func:`dmipy_analytic.restricted.matrix_method._echo` (the one propagator of the package) with a second position matrix
for the second gradient direction: ``B_psi = R(psi) B R(psi)^T``, ``R`` the rotation of the pore's mode space, built
from the position matrix and eigenvalues of :class:`~dmipy_analytic.restricted.matrix_method.MatrixPore`. The cylinder's
modes ``J_m(a r) cos(m theta)`` are completed by ``J_m(a r) sin(m theta)`` (``m >= 1``), turned by ``m psi``; the ball's
``(l, n)`` modes by their ``2 l + 1`` azimuthal partners, the position operator along ``z`` scaled by
``sqrt(((l+1)^2 - m^2))/(l+1)`` in the sector ``m`` and turned by the Wigner matrices ``exp(-i psi J_y)``. The completed
bases are larger than the plain ones (the ball's has ``n sum_l (2 l + 1)`` modes): :data:`DDE_MODES` are smaller than the
single-axis defaults, and ``n_modes`` is the caller's argument to refine.

**Limits (all tested).**

* ``psi = 0``: the signal is the single-axis signal of the concatenated waveform
  (:func:`dmipy_analytic.restricted.matrix_method.matrix_restricted_signal`), for any pore, since the product of the two
  blocks' propagators along one axis is the propagator of the concatenation; ``psi = pi`` is the same with block 2
  reversed. This is the exact equivalence of a DDE at ``psi = 0`` with a single encoding. It is NOT a single PGSE of
  doubled q-area: for Gaussian compartments ``B(0) = 2 b n n^T`` is a single PGSE of doubled ``b`` (q-area ``sqrt(2)``
  larger), and for a restricted pore at long ``tm`` the signal is the square of the single-block signal. A single PGSE of
  double q-area is the two blocks superposed in time, which is not a DDE. In the narrow-pulse limit ``delta -> 0`` with
  ``tm = 0`` and ``second_block_sign = +1`` the two inner pulses cancel and the DDE at ``psi = 0`` is a PGSE of the
  q-area of one block and the lobe separation ``2 Delta``, to ``O(delta / Delta)`` for finite ``delta``.
* ``tm -> infinity`` (``tm`` much longer than ``a^2 / (lambda_1 D)``, ``lambda_1`` the first non-zero eigenvalue of the
  unit pore): every mode but the uniform one has decayed during the mixing and the signal factorises,
  ``E(psi) -> E_1(n1) E_1(n2)``, each factor the single-block signal. For an isotropic pore (the sphere, or the cylinder
  with both gradients in its cross-section) the factors do not depend on the direction and the angular modulation
  vanishes: ``E(psi)`` is constant. A pore whose single-block signal depends on the direction (a cylinder with an
  oblique gradient, a plane) keeps a modulation through its orientation; this module does not hold that case.
* low ``g``: the second cumulant of an isotropic pore is ``ln E = A + C cos(psi)``, so ``E(pi/2)`` is the geometric mean
  of ``E(0)`` and ``E(pi)``.

**Assumptions.** Impermeable walls, no relaxation, a uniform start, one free diffusivity, ideal rectangular lobes, no
exchange between the blocks. Gradient waveforms are sampled on the step ``dt``; ``delta``, ``Delta`` and ``tm`` are whole
numbers of steps (refused otherwise).

Sources: Mitra PP (1995), Phys. Rev. B 51:15074 (the DDE experiment and its angular dependence); Ozarslan E, Basser PJ
(2008), J. Chem. Phys. 128:154511 (the DDE signal of a restricted pore); Callaghan PT (1997), J. Magn. Reson. 129:74-84
(the matrix propagation); Edmonds AR (1957), Angular Momentum in Quantum Mechanics (the rotation matrices).
"""
import numpy as np

from .constants import GAMMA
from .gaussian import tensor_btensor
from .restricted.matrix_method import MatrixPore, _echo

__all__ = ["block_waveform", "dde_waveform", "dde_b_value", "dde_btensor", "gaussian_dde", "restricted_dde",
           "DDE_MODES"]

#: the series truncation of :func:`restricted_dde` when none is given: the cylinder's ``(angular, radial)`` and the
#: sphere's ``(angular, radial)`` orders (smaller than the single-axis defaults: the completed basis is several times
#: larger, see the module text)
DDE_MODES = {"cylinder": (12, 6), "sphere": (7, 4)}


# ------------------------------------------------------------------------------------------------------ timing
def _steps(name, value, dt):
    """``value / dt`` as a whole number of steps, or a refusal by name."""
    n = int(round(float(value) / dt))
    if n < 0 or abs(n * dt - float(value)) > 1e-9 * max(abs(float(value)), dt):
        raise ValueError(f"{name} = {value!r} s is not a whole number of steps of dt = {dt!r} s")
    return n


def _check_durations(delta, Delta, tm=None):
    """Refuse, by name, a duration (``delta``, ``Delta``, and the mixing time ``tm`` when given) that is negative or not
    finite. The durations are concrete (static) numbers, also in the JAX twins. Shared by both backends and by the b-value
    and the waveform, so no b is computed from one."""
    for name, value in (("delta", delta), ("Delta", Delta), ("tm", tm)):
        if value is None:
            continue
        v = float(value)
        if not np.isfinite(v):
            raise ValueError(f"{name} = {value!r} s is not finite")
        if v < 0.0:
            raise ValueError(f"{name} = {value!r} s is negative; durations are non-negative")


def _timing(delta, Delta, tm, dt):
    _check_durations(delta, Delta, tm)
    dt = float(dt)
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt, the step, is a positive finite number, not {dt!r}")
    n_delta, n_Delta, n_tm = _steps("delta", delta, dt), _steps("Delta", Delta, dt), _steps("tm", tm, dt)
    if n_delta < 1:
        raise ValueError(f"delta must be at least one step of dt = {dt!r} s, not {delta!r}")
    if n_Delta < n_delta:
        raise ValueError(f"the lobe separation Delta ({Delta!r} s, start to start) is at least the lobe duration "
                         f"delta ({delta!r} s)")
    return n_delta, n_Delta, n_tm


def block_waveform(g, delta, Delta, dt):
    """The effective waveform of one block, ``(Delta + delta) / dt`` samples (T/m): ``+g`` for ``delta``, nothing until
    ``Delta``, ``-g`` for ``delta``."""
    n_delta, n_Delta, _ = _timing(delta, Delta, 0.0, dt)
    w = np.zeros(n_Delta + n_delta)
    w[:n_delta], w[n_Delta:] = float(g), -float(g)
    return w


def dde_waveform(g, delta, Delta, tm, dt, *, second_block_sign=1):
    """The two blocks on one timeline: ``(a1, a2)``, each ``(n_t,)`` amplitudes (T/m) per step ``dt``, block 1 in the
    first ``Delta + delta`` and block 2 after the mixing time ``tm``; the gradient is
    ``a1 n1 + a2 n2``. ``second_block_sign`` is ``+1`` (block 2 as block 1) or ``-1`` (block 2 reversed)."""
    if second_block_sign not in (1, -1):
        raise ValueError(f"second_block_sign is +1 or -1, not {second_block_sign!r}")
    block = block_waveform(g, delta, Delta, dt)
    _, _, n_tm = _timing(delta, Delta, tm, dt)
    n_b = len(block)
    a1, a2 = np.zeros(2 * n_b + n_tm), np.zeros(2 * n_b + n_tm)
    a1[:n_b] = block
    a2[n_b + n_tm:] = second_block_sign * block
    return a1, a2


# ------------------------------------------------------------------------------------------------------ Gaussian
def _psi(psi):
    p = np.atleast_1d(np.asarray(psi, np.float64))
    if p.ndim != 1 or not np.all(np.isfinite(p)):
        raise ValueError(f"psi is a finite angle or a 1-D array of angles (rad), not {psi!r}")
    return p


def dde_b_value(g, delta, Delta):
    """The b-value of one block, ``gamma^2 g^2 delta^2 (Delta - delta / 3)`` (s/m^2) (Stejskal and Tanner 1965)."""
    _check_durations(delta, Delta)
    delta, Delta = float(delta), float(Delta)           # ``g`` is left as given: it may be a traced array (grad, jit)
    if Delta < delta:
        raise ValueError(f"the lobe separation Delta ({Delta!r} s) is at least the lobe duration delta ({delta!r} s)")
    return (GAMMA * g * delta) ** 2 * (Delta - delta / 3.0)


def _check_shapes(n1, plane_normal):
    """The static check: both are 3-vectors (shape only, so it is valid on traced arrays)."""
    n1_shape, k_shape = np.shape(n1), np.shape(plane_normal)
    if n1_shape != (3,) or k_shape != (3,):
        raise ValueError(f"n1 and plane_normal are 3-vectors, not shapes {n1_shape} and {k_shape}")


def _check_plane(n1, plane_normal):
    """The two 3-vectors, validated (3-vectors, non-zero, ``plane_normal`` perpendicular to ``n1``): needs concrete
    values, so the JAX twin calls it only on concrete inputs."""
    _check_shapes(n1, plane_normal)
    n1, k = np.asarray(n1, np.float64), np.asarray(plane_normal, np.float64)
    if np.linalg.norm(n1) == 0.0 or np.linalg.norm(k) == 0.0:
        raise ValueError("n1 and plane_normal are not zero vectors")
    if abs(n1 @ k) > 1e-9 * np.linalg.norm(n1) * np.linalg.norm(k):
        raise ValueError(f"plane_normal is perpendicular to n1 (the plane of the two blocks), n1.k = {n1 @ k!r}")
    return n1, k


def _directions(xp, psi, n1, k):
    """``n1`` and ``n2(psi)`` (psi, 3): ``n1`` turned by ``psi`` about ``k`` (Rodrigues, ``k`` perpendicular to ``n1``),
    both normalised; ``xp`` the array module (numpy, or jax.numpy for the twin)."""
    n1, k = n1 / xp.linalg.norm(n1), k / xp.linalg.norm(k)
    c, s = xp.cos(psi)[:, None], xp.sin(psi)[:, None]
    return n1, c * n1 + s * xp.cross(k, n1)


def _btensor(xp, psi, b, n1, k):
    """``b (n1 n1^T + n2 n2^T)`` (psi, 3, 3) for the single-block b-value ``b``."""
    n1, n2 = _directions(xp, psi, n1, k)
    return b * (xp.outer(n1, n1)[None] + xp.einsum("mi,mj->mij", n2, n2))


def dde_btensor(psi, g, delta, Delta, n1, plane_normal):
    """The summed two-block b-tensor ``b (n1 n1^T + n2 n2^T)`` (psi, 3, 3), s/m^2, for the angles ``psi`` (rad), ``n2`` being
    ``n1`` turned by ``psi`` about ``plane_normal`` (perpendicular to ``n1``); exact for any mixing time (see the module
    text)."""
    n1, k = _check_plane(n1, plane_normal)
    return _btensor(np, _psi(psi), dde_b_value(g, delta, Delta), n1, k)


def gaussian_dde(psi, g, delta, Delta, diffusion_tensor, n1, plane_normal):
    """``E(psi) = exp(-<B(psi), D>)`` of a Gaussian compartment of diffusion tensor ``diffusion_tensor`` (3, 3) m^2/s,
    for the angles ``psi`` (rad): :func:`dde_btensor` contracted by
    :func:`dmipy_analytic.gaussian.tensor_btensor`."""
    return tensor_btensor(dde_btensor(psi, g, delta, Delta, n1, plane_normal), np.asarray(diffusion_tensor))


# ------------------------------------------------------------------------------------------------------ restricted
def _cylinder_basis(pore, n_modes):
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


def _sphere_basis(pore, n_modes):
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


def _modes(shape, n_modes):
    if shape not in DDE_MODES:
        raise ValueError(f"a restricted DDE is held for a 'cylinder' (gradients across it) or a 'sphere', not {shape!r}")
    key = DDE_MODES[shape] if n_modes is None else tuple(int(x) for x in n_modes)
    if len(key) != 2:
        raise ValueError(f"n_modes is the pair (angular, radial) for a {shape}, not {n_modes!r}")
    return key


def restricted_dde(shape, psi, g, delta, Delta, tm, D, size_m, dt, *, n_modes=None, second_block_sign=1):
    """The magnitude ``|E(psi)|`` of the DDE signal of a restricted pore (``shape`` ``"cylinder"``, the gradients across
    it, or ``"sphere"``) for the angles ``psi`` (rad), the diameter ``size_m`` (m), the diffusivity ``D`` (m^2/s) and the
    two blocks of :func:`dde_waveform` (``g`` T/m, ``delta``, ``Delta``, ``tm`` s, ``dt`` the step, s): the ordered
    product of the pore's propagators, one matrix exponential per run of constant gradient (the primitive of
    :mod:`dmipy_analytic.restricted.matrix_method`), exact up to ``n_modes`` (:data:`DDE_MODES` when not given).
    Returns an array shaped as ``psi``."""
    key = _modes(str(shape), n_modes)
    p = _psi(psi)
    a1, a2 = dde_waveform(g, delta, Delta, tm, dt, second_block_sign=second_block_sign)
    pore = MatrixPore(shape, size_m, D, n_modes=key)
    lam, B, rot = (_cylinder_basis if shape == "cylinder" else _sphere_basis)(pore, key)
    out = np.empty(len(p))
    for k, ang in enumerate(p):
        R = rot(ang)
        stack = np.stack([B, R @ B @ R.T])                      # the position matrices along n1 and along n2(psi)
        out[k] = abs(_echo(lam, float(D), stack, np.stack([a1, a2], axis=1), float(dt)))
    return out.reshape(np.shape(psi)) if np.ndim(psi) else out[:1].reshape(())
