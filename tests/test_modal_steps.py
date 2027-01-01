"""The exact steps of ``BlochTorrey1D``: against the whole cell matrix exponentiated step by step, and what a curve costs."""
import numpy as np
import pytest

from dmipy_analytic import _modal_steps
from dmipy_analytic.bloch_torrey import BlochTorrey1D
from dmipy_analytic.constants import GAMMA

D, DT = 2.1e-9, 7.3e-5
STEPS = np.arange(171)
PULSES = np.where((STEPS >= 7) & (STEPS < 48), 1.0, 0.0) + np.where((STEPS >= 101) & (STEPS < 142), 1.0, 0.0)
COSINE = np.cos(2 * np.pi * 2.3 * (STEPS + 0.5) / len(STEPS))
EVERYTHING = dict(permeability=2.7e-5, membrane_relaxivity=1.3e-5, wall_relaxivity=(0.7e-5, 2.9e-5), R2=(9.0, 31.0), omega=(-70.0, 210.0),
                  background_gradient=0.017, density=(1.0, 0.4), binding_reactivity=1.1e-4, dwell_time=3.1e-3, bound_R2=77.0, bound_omega=130.0)
CASES = {
    "closed": ([2e-6, 9.3e-6], {}),
    "everything": ([-4.1e-6, 1e-6, 6.3e-6], EVERYTHING),
    "opening membrane": ([-4.1e-6, 1e-6, 6.3e-6], dict(permeability=[0.0, 6e-5], permeability_breakpoints=[60 * DT], density=(1.0, 0.0))),
}


def whole(model, G, flips):
    """The magnetisation of every state: the operator on the cells and the field in one matrix, one dense exponential a step."""
    expm = pytest.importorskip("scipy.linalg").expm
    m = (model.mass0 / model.sqrt_w).astype(complex)
    after = [round(b / DT) for b in model.permeability_breakpoints]
    kept = {}
    for k, g in enumerate(G):
        if k in flips:
            m = np.conj(m)
        piece = sum(k >= b for b in after)
        if (piece, g) not in kept:
            A = (model.U[piece] * model.lam[piece]) @ model.U[piece].T
            kept[piece, g] = expm(DT * (A - np.diag(model.R2_state + 1j * (model.omega_state + GAMMA * g * model.x_state))))
        m = kept[piece, g] @ m
    return (np.conj(m) if len(G) in flips else m) * model.sqrt_w


@pytest.mark.parametrize("cells, flips", [(60, ()), (60, (73,)), (60, (73, len(STEPS))), (400, (73,))],
                         ids=["gradient echo", "one 180", "a 180 at the end", "a fine grid, the slowest modes"])
@pytest.mark.parametrize("name", CASES)
def test_the_signal_is_the_whole_matrix_step_by_step(name, flips, cells, monkeypatch):
    edges, kwargs = CASES[name]
    model = BlochTorrey1D(edges, D, n_cells=cells, **kwargs)
    monkeypatch.setattr(BlochTorrey1D, "_halved", None)                       # the exact steps answer, not the split
    G = np.array([0.31 * PULSES, 0.043 * PULSES, 0.19 * np.round(4 * COSINE) / 4])
    got = {pool: model.signal(G, DT, refocus=flips, pool=pool, by_layer=True) for pool in ("total", "free", "bound")}
    total = model.signal(G, DT, refocus=flips)
    lay = np.concatenate([model.layer, model.pool_side])
    for row, g in enumerate(G):
        m = whole(model, g, set(flips)) / model.mass0.sum()
        assert abs(total[row] - m.sum()) <= 1e-6 * (1.0 - abs(m.sum()))
        for pool, keep in (("total", True), ("free", model.free), ("bound", ~model.free)):
            want = [np.where(keep & (lay == i), m, 0.0).sum() for i in range(model.n_layers)]
            np.testing.assert_allclose(got[pool][row], want, rtol=0, atol=2e-6 * (1.0 - abs(m.sum())))


@pytest.mark.parametrize("wave", [PULSES - PULSES[::-1].mean(), COSINE], ids=["pulses", "cosine"])
def test_rows_of_one_call_are_the_calls_alone(wave):
    model = BlochTorrey1D([0.0, 11.3e-6], D, n_cells=300)
    strengths = np.array([0.0, 0.013, 0.17, 0.29])
    together = model.signal(strengths[:, None] * wave, DT)
    alone = [model.signal(s * wave, DT) for s in strengths]
    np.testing.assert_allclose(together, alone, rtol=0, atol=2e-8)


def test_fifty_strengths_make_no_more_exponentials_than_a_table(monkeypatch):
    model = BlochTorrey1D([0.0, 7.3e-6], D, n_cells=300)
    made, real = [], _modal_steps.expm1
    monkeypatch.setattr(_modal_steps, "expm1", lambda A: made.append(A.shape[:-1]) or real(A))
    one, fifty = [], []
    for counted, strengths in ((one, [0.3]), (fifty, np.linspace(0.006, 0.3, 50))):
        made.clear()
        model.signal(np.outer(strengths, COSINE), DT)
        counted += made
    assert fifty == one and len(one) <= 3 and all(matrices <= 20 and modes <= 54 for matrices, modes in one)
    made.clear()
    model.signal(0.3 * PULSES[None], DT)
    assert all(matrices <= 2 for matrices, _ in made)                         # both pulses are one matrix, the pauses another at most


def test_a_loss_of_a_tenth_of_a_billionth_keeps_its_digits():
    """Water crosses 50 nm some thousand times within a step; the loss of a mode is ``8 w^2 / (pi n)^4`` over its rate."""
    width, g = 0.05e-6, np.full(40, 0.11)
    n = np.arange(1, 400, 2)
    rate = D * (np.pi * n / width) ** 2
    T = len(g) * DT
    loss = float((GAMMA * 0.11 * width) ** 2 * np.sum(8.0 / (np.pi * n) ** 4 * (T / rate - (1.0 - np.exp(-rate * T)) / rate ** 2)))
    got = 1.0 - abs(BlochTorrey1D([0.0, width], D, n_cells=160).signal(g, DT))
    assert 1e-11 < loss < 1e-9
    assert got == pytest.approx(loss, rel=2e-5, abs=0)


@pytest.mark.parametrize("reach", [0.3, 3.0, 17.0, 40.0])
def test_a_table_has_nodes_enough(reach):
    from dmipy_analytic.restricted.matrix_method import _table_nodes

    assert _modal_steps.nodes_for(reach) >= _table_nodes(reach) - 2
    nodes, y = _modal_steps.nodes_for(reach), np.linspace(-1, 1, 301)
    angle = np.pi * (np.arange(nodes) + 0.5) / nodes
    series = np.polynomial.chebyshev.chebfit(np.cos(angle), np.exp(1j * reach * np.cos(angle)), nodes - 1)
    assert np.max(np.abs(np.polynomial.chebyshev.chebval(y, series) - np.exp(1j * reach * y))) < 1e-13


def test_the_exponential_less_one():
    expm = pytest.importorskip("scipy.linalg").expm
    rng = np.random.default_rng(5)
    for size in (1e-9, 0.2, 6.0, 300.0):
        A = rng.normal(size=(3, 9, 9)) + 1j * rng.normal(size=(3, 9, 9))
        A = size * (1j * (A + np.swapaxes(A, -1, -2).conj()) / 20 - np.diag(np.linspace(0, 1, 9)))
        want = np.stack([expm(a) for a in A]) - np.eye(9) if size > 1e-6 else A + A @ A / 2
        np.testing.assert_allclose(_modal_steps.expm1(A), want, rtol=0, atol=1e-13 * max(size, 1.0) if size > 1e-6 else 1e-24)
    assert not _modal_steps.expm1(np.zeros((2, 4, 4))).any()


def test_modes_a_half_step_extinguishes_are_not_missed(monkeypatch):
    """A stated number of sub-steps is played as it always was, without the modes no step sees."""
    import dmipy_analytic.bloch_torrey as solver

    edges, kwargs = CASES["opening membrane"]
    model = BlochTorrey1D(edges, D, n_cells=300, **kwargs)
    G = 0.17 * COSINE[None]
    short = model.signal(G, DT, refocus=(73,), sub_steps=3)
    monkeypatch.setattr(solver, "EXTINCT", np.inf)
    np.testing.assert_allclose(short, model.signal(G, DT, refocus=(73,), sub_steps=3), rtol=1e-12)


def all_modes(model, G):
    """Every mode of the cells in exact steps: what fewer of them are held to."""
    U, x = model.U[0], model.x_state
    operator = _modal_steps.Operator(model.lam[0], U.T @ ((model.R2_state + 1j * model.omega_state)[:, None] * U), -1j * (U.T @ (x[:, None] * U)),
                                     0.0, float(np.abs(x).max()))
    c = _modal_steps.play([operator], U.T @ (model.mass0 / model.sqrt_w), G, DT, GAMMA, flips=set())
    return (U @ c) * model.sqrt_w[:, None] / model.mass0.sum()


def test_a_wide_gap_takes_more_modes_than_it_begins_with():
    model = BlochTorrey1D([0.0, 83e-6], D, n_cells=300)
    G = 0.021 * COSINE[None]
    want = abs(all_modes(model, G).sum())
    assert abs(model.signal(G, DT))[0] == pytest.approx(want, rel=0, abs=2e-6 * (1.0 - want))


def test_layers_are_as_exact_as_their_sum():
    """Water begins on one side of a membrane. Its sum hardly changes, what each side holds changes at once."""
    model = BlochTorrey1D([0.0, 9e-6, 21e-6], D, permeability=2e-4, density=(1.0, 0.0), n_cells=300)
    G = np.full((1, 1), 0.004)
    m = all_modes(model, G)
    want = [m[model.layer == i].sum() for i in (0, 1)]
    np.testing.assert_allclose(model.signal(G, DT, by_layer=True)[0], want, rtol=0, atol=1e-9)


def test_a_run_of_a_hundred_radians_is_made_of_parts():
    model = BlochTorrey1D([0.0, 61e-6], D, n_cells=600)
    strengths = np.linspace(0.001, 2.2, 120)
    G = np.outer(strengths, np.r_[np.full(80, 1.0), np.full(80, -1.0)])
    assert GAMMA * 2.2 * 80 * DT * 30.5e-6 > 2.5 * _modal_steps.LONGEST_REACH
    alone = [model.signal(G[k], DT) for k in (3, 60, 119)]
    assert abs(alone[0]) > 0.1
    np.testing.assert_allclose(model.signal(G, DT)[[3, 60, 119]], alone, rtol=0, atol=1e-6)
