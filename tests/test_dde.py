"""``dmipy_analytic.dde`` -- the DDE signal as a function of the angle between its two blocks.

Oracles, each independent of the code under test:

* Gaussian compartments: the b-tensor integrated in the time domain from a sampled three-component gradient
  (``B = sum F F^T dt``, ``F = gamma int g dt``) equals the closed summed form exactly, has no cross term and no
  mixing-time
  dependence, and the signal is ``exp(-<B, D>)`` evaluated here by an explicit ``einsum`` and, for the stick, by its
  closed form ``exp(-b D (cos^2 a1 + cos^2 a2))``;
* restricted pores against :func:`matrix_restricted_signal` on the single-axis concatenated waveform (``psi = 0``;
  ``psi = pi`` with the second block reversed), at long mixing time against the product of two single-block signals
  (``psi``-independent for an isotropic pore), and, at an intermediate ``psi``, against the second-cumulant form
  ``ln E = A + C cos(psi)`` of an isotropic pore with ``A`` and ``C`` read off the two single-axis ends;
* the position operator turned by ``psi`` against direct quadrature of ``y = r sin(theta)`` (the cylinder).
"""
import numpy as np
import numpy.testing as npt
import pytest
from scipy import special

from dmipy_analytic import dde
from dmipy_analytic.constants import GAMMA
from dmipy_analytic.restricted.matrix_method import MatrixPore, matrix_restricted_signal

from .restricted.turned_basis import cylinder_basis, sphere_basis

D0 = 2e-9
A = 5e-6          # pore radius, m
DT = 1e-4         # step, s
DELTA, BIG_DELTA = 3e-3, 20e-3


def _time_domain_btensor(a1, a2, n1, n2, dt):
    """``sum_t F F^T dt`` for the sampled gradient ``a1 n1 + a2 n2``, ``F = gamma int g`` its running integral (the
    dephasing; the exact integral of a piecewise-constant waveform is the cumulative sum, and ``F F^T`` is integrated
    exactly over each step as the average of ``F_k F_{k+1}`` forms)."""
    G = a1[:, None] * n1[None, :] + a2[:, None] * n2[None, :]
    F = np.vstack([np.zeros((1, 3)), np.cumsum(G, axis=0) * dt]) * GAMMA          # F at the step edges
    f0, f1 = F[:-1], F[1:]
    # F is linear on a step: the integral of F F^T over it is dt (2 f0 f0^T + f0 f1^T + f1 f0^T + 2 f1 f1^T) / 6
    return dt / 6.0 * (2 * np.einsum("ki,kj->ij", f0, f0) + np.einsum("ki,kj->ij", f0, f1)
                       + np.einsum("ki,kj->ij", f1, f0) + 2 * np.einsum("ki,kj->ij", f1, f1))


# ============================================================================================ Gaussian
@pytest.mark.parametrize("tm", [0.0, 7e-3, 0.2])
def test_btensor_equals_time_domain_integral_and_has_no_cross_term(tm):
    n1 = np.array([0.0, 0.6, 0.8])
    k = np.array([1.0, 0.0, 0.0])
    psi = np.array([0.0, 0.4, np.pi / 2, 2.5])
    closed = dde.dde_btensor(psi, 0.05, DELTA, BIG_DELTA, n1, k)
    b = dde.dde_b_value(0.05, DELTA, BIG_DELTA)
    a1, a2 = dde.dde_waveform(0.05, DELTA, BIG_DELTA, tm, DT)
    _, n2 = dde._directions(np, psi, n1, k)
    for i in range(len(psi)):
        npt.assert_allclose(_time_domain_btensor(a1, a2, n1, n2[i], DT), closed[i], rtol=1e-12, atol=1e-13 * b)
        # no cross term: the same integral with each block alone sums to the total
        alone = (_time_domain_btensor(a1, 0 * a2, n1, n2[i], DT) + _time_domain_btensor(0 * a1, a2, n1, n2[i], DT))
        npt.assert_allclose(alone, closed[i], rtol=1e-12, atol=1e-13 * b)


def test_gaussian_signal_is_exp_minus_contraction_of_the_summed_btensor():
    n1 = np.array([0.0, 0.0, 1.0])
    k = np.array([0.0, 1.0, 0.0])
    Dt = np.array([[1.7, 0.3, 0.1], [0.3, 0.6, -0.2], [0.1, -0.2, 0.4]]) * 1e-9
    psi = np.linspace(0.0, np.pi, 7)
    E = dde.gaussian_dde(psi, 0.04, DELTA, BIG_DELTA, Dt, n1, k)
    b = (GAMMA * 0.04 * DELTA) ** 2 * (BIG_DELTA - DELTA / 3)
    n2 = np.stack([np.sin(psi) * 0 + np.sin(psi) * 1.0, 0 * psi, np.cos(psi)], axis=1)      # n1 = z turned about y
    expect = np.exp(-b * (np.einsum("i,ij,j->", n1, Dt, n1) + np.einsum("mi,ij,mj->m", n2, Dt, n2)))
    npt.assert_allclose(E, expect, rtol=1e-13)


def test_stick_modulation_and_isotropic_ball_flatness():
    n1 = np.array([1.0, 0.0, 0.0])
    k = np.array([0.0, 0.0, 1.0])
    axis = np.array([0.0, 1.0, 0.0])
    D_par = 2e-9
    stick = np.outer(axis, axis) * D_par
    psi = np.linspace(0, np.pi, 5)
    b = dde.dde_b_value(0.05, DELTA, BIG_DELTA)
    E = dde.gaussian_dde(psi, 0.05, DELTA, BIG_DELTA, stick, n1, k)
    npt.assert_allclose(E, np.exp(-b * D_par * np.sin(psi) ** 2), rtol=1e-13)          # n2.axis = sin(psi)
    ball = dde.gaussian_dde(psi, 0.05, DELTA, BIG_DELTA, D0 * np.eye(3), n1, k)
    npt.assert_allclose(ball, np.exp(-2 * b * D0), rtol=1e-13)


def test_gaussian_psi_zero_is_single_pgse_of_doubled_b_not_doubled_q():
    """At ``psi = 0`` the Gaussian signal is a single PGSE of doubled ``b`` (q-area ``sqrt(2)`` larger): the doubled q-area
    PGSE (b four times as large) is not equal to it."""
    n1, k = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    Dt = D0 * np.eye(3)
    E0 = dde.gaussian_dde(0.0, 0.03, DELTA, BIG_DELTA, Dt, n1, k)[0]
    b1 = dde.dde_b_value(0.03, DELTA, BIG_DELTA)
    npt.assert_allclose(E0, np.exp(-2 * b1 * D0), rtol=1e-13)
    npt.assert_allclose(dde.dde_b_value(np.sqrt(2) * 0.03, DELTA, BIG_DELTA), 2 * b1, rtol=1e-13)
    assert abs(E0 - np.exp(-b1 * D0 * 4)) > 1e-3 * E0


# ============================================================================================ restricted
SHAPES = [("cylinder", (6, 4)), ("sphere", (5, 3))]


@pytest.mark.parametrize("shape,modes", SHAPES)
@pytest.mark.parametrize("tm", [0.0, 4e-3])
def test_psi_zero_and_pi_equal_the_single_axis_concatenated_waveform(shape, modes, tm):
    g = 0.15
    E = dde.restricted_dde(shape, [0.0, np.pi], g, DELTA, BIG_DELTA, tm, D0, 2 * A, DT, n_modes=modes)
    a1, a2 = dde.dde_waveform(g, DELTA, BIG_DELTA, tm, DT)
    ref0 = matrix_restricted_signal(shape, a1 + a2, DT, D0, 2 * A, n_modes=modes)
    refpi = matrix_restricted_signal(shape, a1 - a2, DT, D0, 2 * A, n_modes=modes)
    npt.assert_allclose(E, [ref0, refpi], rtol=1e-10)
    assert abs(ref0 - refpi) > 1e-3          # the two ends differ: the test has teeth


@pytest.mark.parametrize("shape,modes", SHAPES)
def test_long_mixing_time_factorises_and_the_modulation_vanishes(shape, modes):
    """``tm`` of 0.5 s against ``a^2 / D`` = 12.5 ms: every non-uniform mode has decayed (the slowest by
    ``exp(-lambda_1 D tm)``, below 1e-30), so ``E(psi) = E_1 E_1`` for the single-block signal of
    ``matrix_restricted_signal``, for every psi."""
    g = 0.25
    psi = np.array([0.0, 0.5, 1.3, np.pi / 2, 2.2, np.pi])
    short = dde.restricted_dde(shape, psi, g, DELTA, BIG_DELTA, 0.0, D0, 2 * A, DT, n_modes=modes)
    long_ = dde.restricted_dde(shape, psi, g, DELTA, BIG_DELTA, 0.5, D0, 2 * A, DT, n_modes=modes)
    E1 = matrix_restricted_signal(shape, dde.block_waveform(g, DELTA, BIG_DELTA, DT), DT, D0, 2 * A, n_modes=modes)
    npt.assert_allclose(long_, E1 * E1, rtol=1e-12)
    assert np.ptp(short) > 1e-2              # at tm = 0 the modulation is there
    assert np.ptp(long_) < 1e-12


@pytest.mark.parametrize("shape,modes", SHAPES)
def test_intermediate_angle_follows_the_second_cumulant_form_of_an_isotropic_pore(shape, modes):
    """``ln E(psi) = A + C cos(psi) + O(g^4)``: ``A`` and ``C`` from the two ends (single-axis concatenations), the
    intermediate angles from the rotated position operator; the residual falls as ``g^4`` (a factor 4 relative to
    ``C`` when ``g`` doubles) and is below 3e-4 of ``C`` at the smaller ``g``."""
    psi = np.array([0.0, 0.7, np.pi / 2, 2.4, np.pi])
    rel = []
    for g in (0.02, 0.04):
        E = dde.restricted_dde(shape, psi, g, DELTA, BIG_DELTA, 2e-3, D0, 2 * A, DT, n_modes=modes)
        L = np.log(E)
        Aa, C = 0.5 * (L[0] + L[-1]), 0.5 * (L[0] - L[-1])
        rel.append(np.max(np.abs(L - (Aa + C * np.cos(psi)))) / abs(C))
        assert abs(C) > 1e-4                 # a modulation to follow
    assert rel[0] < 3e-4
    assert 3.0 < rel[1] / rel[0] < 5.0


@pytest.mark.parametrize("shape,modes", SHAPES)
def test_symmetries_in_psi(shape, modes):
    """``E(-psi) = E(psi)`` (reflection of the pore), the period ``2 pi``, and reversing the second block is
    ``psi -> psi + pi``, i.e. ``E(psi; -1) = E(pi - psi; +1)``."""
    psi = np.array([0.4, 1.1, 2.0])
    kw = dict(g=0.15, delta=DELTA, Delta=BIG_DELTA, tm=2e-3, D=D0, size_m=2 * A, dt=DT, n_modes=modes)
    E = dde.restricted_dde(shape, psi, **kw)
    npt.assert_allclose(dde.restricted_dde(shape, -psi, **kw), E, rtol=1e-10)
    npt.assert_allclose(dde.restricted_dde(shape, psi + 2 * np.pi, **kw), E, rtol=1e-10)
    npt.assert_allclose(dde.restricted_dde(shape, psi, second_block_sign=-1, **kw),
                        dde.restricted_dde(shape, np.pi - psi, **kw), rtol=1e-10)
    assert np.max(np.abs(dde.restricted_dde(shape, psi, second_block_sign=-1, **kw) - E)) > 1e-3


@pytest.mark.filterwarnings("ignore:n_modes=:UserWarning")   # the deliberately small truncation is the refinement study's own
def test_narrow_pulse_tm_zero_is_a_pgse_of_one_block_q_and_twice_the_separation():
    """``psi = 0``, ``tm = 0``, same polarity: the two inner pulses cancel, leaving a PGSE of the q-area of one block and
    the lobe separation ``2 Delta + delta``, up to the ``O(delta)`` separation of the inner lobes: the difference
    halves with ``delta`` at fixed q-area."""
    q_area, Delta, size = 0.2 * 2e-3, 12e-3, 2 * A
    errs = []
    for dt, n_delta in ((1e-4, 4), (5e-5, 4)):
        delta = n_delta * dt
        g = q_area / delta
        E = dde.restricted_dde("cylinder", [0.0], g, delta, Delta, 0.0, D0, size, dt, n_modes=(6, 4))[0]
        pgse = dde.block_waveform(g, delta, 2 * Delta + delta, dt)
        errs.append(abs(E - matrix_restricted_signal("cylinder", pgse, dt, D0, size, n_modes=(6, 4))))
    assert errs[0] < 0.05 and errs[1] < 0.6 * errs[0] and errs[1] > 0


def test_cylinder_rotated_position_operator_is_y_by_direct_quadrature():
    """``R(pi/2) B R(pi/2)^T`` couples ``J_m(a r) cos(m theta)`` to ``J_m'(a' r) sin(m' theta)`` by the matrix element of
    ``y = r sin(theta)``, quadratured here from the Bessel functions and the Neumann roots."""
    n_modes = (4, 3)
    pore = MatrixPore("cylinder", 2 * A, D0, n_modes=n_modes)
    lam, B, rot = cylinder_basis(pore, n_modes)
    By = rot(np.pi / 2) @ B @ rot(np.pi / 2).T
    m_max, n_max = n_modes
    m = np.repeat(np.arange(m_max + 1), n_max)
    n = np.tile(np.arange(n_max), m_max + 1)
    sin = np.flatnonzero(m >= 1)
    n_c = len(m)
    r = np.linspace(0.0, 1.0, 20001)
    th = np.linspace(0.0, 2 * np.pi, 8001)

    def radial(i):
        from dmipy_analytic.restricted.matrix_method import cylinder_neumann_roots
        al = cylinder_neumann_roots(int(m[i]), n_max)[n[i]]
        f = special.jv(int(m[i]), al * r)
        return f / np.sqrt(np.trapezoid(f * f * r, r))

    checked = 0
    for ic in range(n_c):
        for js, jc in enumerate(sin):
            if abs(m[ic] - m[jc]) != 1:
                continue
            ang = np.trapezoid(np.cos(m[ic] * th) * np.sin(th) * np.sin(m[jc] * th), th)
            ang /= np.sqrt((2 * np.pi if m[ic] == 0 else np.pi) * np.pi)
            exp = A * np.trapezoid(radial(ic) * radial(jc) * r * r, r) * ang
            npt.assert_allclose(By[ic, n_c + js], exp, atol=2e-4 * A)
            checked += 1
    assert checked > 10 and np.max(np.abs(By[:n_c, n_c:])) > 0.1 * A


def test_sphere_position_operators_by_direct_quadrature():
    """The ball's completed basis ``j_l(b r) Y_lm`` (Condon-Shortley phase): ``B`` is the matrix element of
    ``z = r cos(theta)`` and ``R(pi/2) B R(pi/2)^T`` that of ``x = r sin(theta) cos(phi)``, each quadratured here from
    ``spherical_jn``, the Neumann roots and ``lpmv`` (no use of the module's Gaunt scaling or Wigner matrices)."""
    from dmipy_analytic.restricted.matrix_method import sphere_neumann_roots
    n_modes = (3, 2)
    l_max, n_max = n_modes
    pore = MatrixPore("sphere", 2 * A, D0, n_modes=n_modes)
    lam, B, rot = sphere_basis(pore, n_modes)
    Bx = rot(np.pi / 2) @ B @ rot(np.pi / 2).T
    states = [(l, n, m) for l in range(l_max + 1) for n in range(n_max) for m in range(-l, l + 1)]
    assert len(states) == len(lam)
    r = np.linspace(0.0, 1.0, 20001)
    ct, wc = np.polynomial.legendre.leggauss(40)
    phi = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)

    def radial(l, n):
        f = special.spherical_jn(l, sphere_neumann_roots(l, n_max)[n] * r)
        return f / np.sqrt(np.trapezoid(f * f * r * r, r))

    def ylm(l, m):                       # (theta nodes, phi nodes), orthonormal, Condon-Shortley
        norm = np.sqrt((2 * l + 1) / (4 * np.pi) * special.factorial(l - m) / special.factorial(l + m)) if m >= 0 else 0
        if m < 0:
            return (-1.0) ** m * np.conj(ylm(l, -m))
        return norm * special.lpmv(m, l, ct)[:, None] * np.exp(1j * m * phi)[None, :]

    st = np.sqrt(1 - ct ** 2)[:, None]
    z_ang = ct[:, None] * np.ones_like(phi)[None, :]
    x_ang = st * np.cos(phi)[None, :]
    wq = wc[:, None] * (2 * np.pi / len(phi))
    rads = {(l, n): radial(l, n) for l in range(l_max + 1) for n in range(n_max)}
    worst = 0.0
    for i, (l, n, m) in enumerate(states):
        for j, (l2, n2, m2) in enumerate(states):
            rad = A * np.trapezoid(rads[(l, n)] * rads[(l2, n2)] * r ** 3, r)
            for op, ang in ((B, z_ang), (Bx, x_ang)):
                a = np.sum(wq * np.conj(ylm(l, m)) * ang * ylm(l2, m2))
                assert abs(a.imag) < 1e-12
                worst = max(worst, abs(op[i, j] - rad * a.real) / A)
    assert worst < 2e-4, worst


def test_cylinder_ground_mode_is_invariant_under_the_rotation():
    pore = MatrixPore("cylinder", 2 * A, D0, n_modes=(4, 3))
    _, B, rot = cylinder_basis(pore, (4, 3))
    for psi in (0.3, 1.9):
        R = rot(psi)
        npt.assert_allclose(R @ R.T, np.eye(len(B)), atol=1e-13)
        npt.assert_allclose(R[:, 0], np.eye(len(B))[:, 0], atol=1e-15)


# ============================================================================================ refusals
def test_refusals():
    with pytest.raises(ValueError, match="whole number of steps"):
        dde.dde_waveform(0.1, 3.05e-3, 20e-3, 0.0, 1e-4)
    with pytest.raises(ValueError, match="perpendicular to n1"):
        dde.dde_btensor(0.1, 0.1, DELTA, BIG_DELTA, [0, 0, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="second_block_sign"):
        dde.dde_waveform(0.1, DELTA, BIG_DELTA, 0.0, DT, second_block_sign=2)
    with pytest.raises(ValueError, match="'cylinder'"):
        dde.restricted_dde("plane", 0.1, 0.1, DELTA, BIG_DELTA, 0.0, D0, 2 * A, DT)
    with pytest.raises(ValueError, match="finite"):
        dde.restricted_dde("cylinder", np.nan, 0.1, DELTA, BIG_DELTA, 0.0, D0, 2 * A, DT)


@pytest.mark.parametrize("delta, Delta, name", [(-3e-3, -2e-3, "delta"), (3e-3, -1e-3, "Delta"), (np.nan, 20e-3, "delta"),
                                                (3e-3, np.inf, "Delta")])
def test_gaussian_refuses_negative_or_nonfinite_durations_before_b(delta, Delta, name):
    """Both negative durations passed the ordering check and gave a signal above 1."""
    with pytest.raises(ValueError, match=rf"{name} = .* (is negative|is not finite)"):
        dde.dde_b_value(0.05, delta, Delta)
    with pytest.raises(ValueError, match=name):
        dde.gaussian_dde(0.3, 0.05, delta, Delta, np.eye(3) * D0, [0, 0, 1], [1, 0, 0])


@pytest.mark.parametrize("tm", [-1e-3, np.nan, np.inf])
def test_waveform_refuses_negative_or_nonfinite_mixing_time(tm):
    with pytest.raises(ValueError, match="tm = .* (is negative|is not finite)"):
        dde.dde_waveform(0.05, DELTA, BIG_DELTA, tm, DT)
    with pytest.raises(ValueError, match="tm = "):
        dde.restricted_dde("cylinder", 0.1, 0.05, DELTA, BIG_DELTA, tm, D0, 2 * A, DT)


def test_restricted_dde_default_uses_the_checked_vector_solver():
    angles = np.array([0.3, 0.8])
    g, tm, target = 0.4, 0.0, 3e-5
    a1, a2 = dde.dde_waveform(g, DELTA, BIG_DELTA, tm, DT)
    args = (DT, D0, 2 * A)
    expected = [matrix_restricted_signal("sphere", np.column_stack(
        (a2 * np.sin(angle), np.zeros_like(a1), a1 + a2 * np.cos(angle))), *args, target_error=target)
        for angle in angles]
    actual, info = dde.restricted_dde("sphere", angles, g, DELTA, BIG_DELTA, tm, D0, 2 * A, DT,
                                     target_error=target, return_info=True)
    npt.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert all(row.truncation_error <= target for row in info)
