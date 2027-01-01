"""The parity lane's declared-intended-change mechanism (``tests/parity_move/parity.py``), and the re-baseline of the
Watson entries of ``g03_orientation`` that uses it.

The mechanism: one committed list of keys, each with a reason line, compared with the committed reference to a stated
relative tolerance instead of with the record taken before; every other key stays identical. The re-baseline: every
declared Watson entry is within 1e-14 (relative, elementwise) of a high-precision reference, in the committed reference
and in the code (``tests/data/watson_ratios/reference.json``, 80 digits, and for kappa above 700
``tests/data/watson_large_kappa/reference.json``, 50 digits; each made by its ``make_reference.py`` with mpmath)."""
import hashlib
import importlib.util
import json
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from dmipy_analytic.harmonics import real_sh
from dmipy_analytic.orientation import watson_sh, watson_zonal_ratios

HERE = Path(__file__).resolve().parent
PARITY_DIR = HERE / "parity_move"
REFERENCE = PARITY_DIR / "reference"
ORACLE = HERE / "data" / "watson_ratios" / "reference.json"
ORACLE_SHA256 = "42b9a89f80fa304023f14bf1dce0c569ec2649e9c4988944fd592d2acc83bec6"
LARGE_ORACLE = HERE / "data" / "watson_large_kappa" / "reference.json"      # 50 digits, l <= 48, kappa above 700
LARGE_ORACLE_SHA256 = "98488cfca5bef47b98e64a695bffc76195b6b29ce88619a88a2ae3e18597457f"
CEILING = 1e-14                    # the stated criterion: a changed entry's new maximum relative error
GROUP = "g03_orientation"

_spec = importlib.util.spec_from_file_location("parity_engine", PARITY_DIR / "parity.py")
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)


# ------------------------------------------------------------------------------------------------ small records
def _write_record(directory, values, group="g"):
    """A record of ``values`` as the engine writes it (``parity.encode``, the group's json and npz)."""
    directory.mkdir(parents=True, exist_ok=True)
    entries, arrays = parity.encode(values)
    np.savez_compressed(directory / f"{group}.npz", **arrays)
    (directory / f"{group}.json").write_text(json.dumps({"status": "ok", "seconds": 0.0, "entries": entries}))


def _declare(directory, keys, rtol=1e-13, reason="a reason"):
    path = directory / "declared_changes.json"
    path.write_text(json.dumps({"rtol": rtol, "changes": [{"group": "g", "key": k, "reason": reason} for k in keys]}))
    return parity.load_declared(path)


@pytest.fixture
def lane(tmp_path):
    """``before`` (the runner's record from the old package), ``committed`` (the re-baselined reference) and a helper to
    write the record of this commit: ``x`` is the declared key, ``y`` an undeclared one."""
    x_old = np.array([1.0, 0.5, 1e-3])
    x_new = x_old * (1 + 3e-15)                       # the intended rounding-level move
    y = np.array([2.0, 4.0])
    _write_record(tmp_path / "before", {"x": x_old, "y": y})
    _write_record(tmp_path / "committed", {"x": x_new, "y": y})
    declared = _declare(tmp_path / "committed", ["x"])

    def after(**values):
        _write_record(tmp_path / "after", {"x": x_new, "y": y, **values})
        return parity.compare(tmp_path / "before", tmp_path / "after", "g", declared)

    return after, x_new, declared


# ------------------------------------------------------------------------------------------------ the mechanism
def test_a_declared_key_within_its_tolerance_is_identical_though_it_differs_from_the_record_before(lane):
    after, _, _ = lane
    status, diffs = after()
    assert (status, diffs) == ("identical", [])


def test_without_the_declaration_the_same_change_fails(lane, tmp_path):
    after, _, _ = lane
    after()
    status, diffs = parity.compare(tmp_path / "before", tmp_path / "after", "g")
    assert status == "DIFFERENT" and diffs[0].startswith("x:")


def test_an_undeclared_change_fails(lane):
    after, x_new, _ = lane
    status, diffs = after(y=np.array([2.0, 4.0 * (1 + 1e-15)]))             # one ulp-scale move of an undeclared key
    assert status == "DIFFERENT"
    assert [d.split(":")[0] for d in diffs] == ["y"]


def test_a_declared_key_off_by_more_than_its_tolerance_fails(lane):
    after, x_new, _ = lane
    status, diffs = after(x=x_new * (1 + 1e-12))                           # 10x the stated tolerance, 1 element each
    assert status == "DIFFERENT"
    assert len(diffs) == 1 and diffs[0].startswith("x: declared change beyond its tolerance")


def test_the_tolerance_is_elementwise_relative(lane):
    after, x_new, _ = lane
    moved = x_new.copy()
    moved[2] *= 1 + 1e-12                                                  # only the small element, by a tiny absolute step
    status, _ = after(x=moved)
    assert status == "DIFFERENT"


def test_a_declared_key_may_not_change_shape_or_dtype(lane):
    after, x_new, _ = lane
    assert after(x=x_new[:2])[0] == "DIFFERENT"
    assert after(x=x_new.astype(np.float32))[0] == "DIFFERENT"


def test_a_declared_key_absent_from_the_new_record_fails(lane, tmp_path):
    _, _, declared = lane
    _write_record(tmp_path / "after", {"y": np.array([2.0, 4.0])})
    status, diffs = parity.compare(tmp_path / "before", tmp_path / "after", "g", declared)
    assert status == "DIFFERENT" and "x: missing" in diffs


def test_a_declaration_of_a_key_in_no_record_fails(tmp_path):
    _write_record(tmp_path / "before", {"y": np.ones(2)})
    _write_record(tmp_path / "after", {"y": np.ones(2)})
    declared = _declare(tmp_path, ["gone"])
    status, diffs = parity.compare(tmp_path / "before", tmp_path / "after", "g", declared)
    assert status == "DIFFERENT" and "gone: declared, but in no record" in diffs


def test_the_declaration_is_per_group(tmp_path):
    _write_record(tmp_path / "before", {"x": np.ones(2)}, group="other")
    _write_record(tmp_path / "after", {"x": np.ones(2) * 2}, group="other")
    declared = _declare(tmp_path, ["x"])                                   # declared for group "g", not "other"
    assert parity.compare(tmp_path / "before", tmp_path / "after", "other", declared)[0] == "DIFFERENT"


@pytest.mark.parametrize("change, message", [
    ({"key": "x*", "reason": "r"}, "pattern"),
    ({"key": "x", "reason": " "}, "no reason"),
])
def test_the_declaration_names_one_key_with_one_reason(tmp_path, change, message):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"rtol": 1e-13, "changes": [{"group": "g", **change}]}))
    with pytest.raises(ValueError, match=message):
        parity.load_declared(path)


def test_the_declaration_refuses_a_duplicate_and_a_missing_tolerance(tmp_path):
    path = tmp_path / "d.json"
    one = {"group": "g", "key": "x", "reason": "r"}
    path.write_text(json.dumps({"rtol": 1e-13, "changes": [one, one]}))
    with pytest.raises(ValueError, match="twice"):
        parity.load_declared(path)
    path.write_text(json.dumps({"changes": [one]}))
    with pytest.raises(ValueError, match="rtol"):
        parity.load_declared(path)


def _run_cli(monkeypatch, before, after, declaration, groups=()):
    script = PARITY_DIR / "check_reference.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(script), str(before), *groups, "--require-all", "--declared", str(declaration)])
    monkeypatch.setitem(sys.modules, "parity", parity)
    monkeypatch.setattr(parity, "record", lambda out, *_: shutil.copytree(after, out, dirs_exist_ok=True))
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    return result.value.code


@pytest.mark.parametrize("rtol", ["1e999", "NaN", "1.01e-12"])
def test_invalid_rtol_cannot_mask_a_wrong_watson_coefficient(tmp_path, monkeypatch, capsys, rtol):
    key = "watson_zonal_ratios/0.5/16"
    reference = parity._load(REFERENCE, GROUP)["arrays"][key]
    assert reference[-1] == 3.4207807981053953e-13
    wrong = reference.copy()
    wrong[-1] = 4.275975997631744e-13
    before, after = tmp_path / "before", tmp_path / "after"
    for path, values in ((before, reference), (after, wrong)):
        _write_record(path, {key: values}, GROUP)
        shutil.copyfile(REFERENCE / "manifest.json", path / "manifest.json")
    declaration = before / "declared_changes.json"
    changes = json.dumps([{"group": GROUP, "key": key, "reason": "Watson correction"}])
    declaration.write_text(f'{{"rtol": {rtol}, "changes": {changes}}}')
    assert _run_cli(monkeypatch, before, after, declaration, [GROUP]) != 0
    assert "'rtol'" in capsys.readouterr().err


@pytest.mark.parametrize(("group", "groups"), [
    ("g99_typo", ()),
    (GROUP, ()),
    ("g09_relaxation", (GROUP,)),
])
def test_cli_refuses_unknown_groups_and_missing_keys(tmp_path, monkeypatch, capsys, group, groups):
    declaration = tmp_path / "declared_changes.json"
    shutil.copytree(REFERENCE, tmp_path, dirs_exist_ok=True)
    data = json.loads(declaration.read_text())
    data["changes"].append({"group": group, "key": "no/such/key", "reason": "review probe"})
    declaration.write_text(json.dumps(data))
    assert _run_cli(monkeypatch, REFERENCE, REFERENCE, declaration, groups) != 0
    assert "no/such/key" in capsys.readouterr().err


@pytest.mark.parametrize(("reference", "new", "expected"), [
    (np.inf, 1.0, "DIFFERENT"),
    (np.inf, -np.inf, "DIFFERENT"),
    (1.0, np.inf, "DIFFERENT"),
    (np.nan, 1.0, "DIFFERENT"),
    (np.nan, np.nan, "identical"),
    (np.inf, np.inf, "identical"),
    (-np.inf, -np.inf, "identical"),
])
def test_declared_nonfinite_values_must_match(tmp_path, reference, new, expected):
    _write_record(tmp_path / "before", {"x": np.array([reference, 1.0])})
    _write_record(tmp_path / "after", {"x": np.array([new, 1.0 + 1e-14])})
    declared = _declare(tmp_path / "before", ["x"])
    status, diffs = parity.compare(tmp_path / "before", tmp_path / "after", "g", declared)
    assert status == expected, diffs


@pytest.mark.parametrize(("reference", "new"), [
    (np.array([0], dtype=np.int64), np.array([-9223372036854775808], dtype=np.int64)),
    (np.array([True]), np.array([False])),
    (np.array(["old"]), np.array(["new"])),
    ("old", "new"),
])
def test_a_non_float_declaration_is_refused_by_key(tmp_path, reference, new):
    before, after = tmp_path / "before", tmp_path / "after"
    _write_record(before, {"x": reference})
    _write_record(after, {"x": new})
    declared = _declare(before, ["x"])
    status, diffs = parity.compare(before, after, "g", declared)
    assert status == "DIFFERENT"
    assert diffs == ["x: a declared change requires a floating-point array or a complex number"]
    assert parity.compare(before, before, "g") == ("identical", [])
    assert parity.compare(before, after, "g")[0] == "DIFFERENT"


# ------------------------------------------------------------------------------------------------ exact tolerance
def _declared_pair(tmp_path, reference, new, rtol=1e-13):
    _write_record(tmp_path / "before", {"x": np.array([reference])})
    _write_record(tmp_path / "after", {"x": np.array([new])})
    declared = _declare(tmp_path / "before", ["x"], rtol=rtol)
    return parity.compare(tmp_path / "before", tmp_path / "after", "g", declared)[0]


@pytest.mark.parametrize("move,status", [(5e-12, "identical"), (2e-11, "DIFFERENT"), (2e-11j, "DIFFERENT")])
def test_a_declared_complex_number_is_held_to_the_modulus_of_its_difference(tmp_path, move, status):
    before, after, committed = (tmp_path / n for n in ("before", "after", "committed"))
    _write_record(before, {"x": 0.98 + 0j})
    _write_record(after, {"x": complex(0.99 * (1 + move))})
    _write_record(committed, {"x": 0.99 + 0j})
    assert parity.compare(before, after, "g", _declare(committed, ["x"]))[0] == status
    assert parity.compare(before, after, "g")[0] == "DIFFERENT"


def test_the_declared_signals_are_the_products_of_every_step_of_the_cosine():
    """The re-baselined cosines of ``calls.py`` in its six pores. The small bases are held to the plain product of the 400 steps' own
    exponentials, with the position matrix in closed form."""
    linalg = pytest.importorskip("scipy.linalg")
    from dmipy_analytic.restricted import matrix_method as mm

    keys = sorted(k for g, k in _declared_all()[1] if g == "g06_matrix_method" and k.endswith("/signal/ogse"))
    entries = json.loads((REFERENCE / "g06_matrix_method.json").read_text())["entries"]
    assert len(keys) == 6
    assert keys == sorted(k for k in entries if k.endswith("/signal/ogse"))
    g, dt = 0.08 * np.cos(8.0 * np.pi * (np.arange(400) + 0.5) / 400), 1e-4
    for shape, size, modes in (("plane", 8e-6, 16), ("cylinder", 6e-6, (8, 6)), ("sphere", 10e-6, (8, 6))):
        pore = mm.MatrixPore(shape, size, 2e-9, n_modes=modes)
        c = np.eye(len(pore.lam), dtype=complex)[0]
        for amplitude in g:
            c = linalg.expm(-dt * mm._generator(2e-9, pore.lam, pore.B[None], (amplitude,))) @ c
        assert abs(complex(entries[f"{shape}/{size!r}/{modes!r}/signal/ogse"]["value"]) - c[0]) < 1e-11


def test_the_tolerance_is_decided_exactly_among_subnormals(tmp_path):
    """A true relative error of 1/9e12 = 1.11e-13 exceeds 1e-13, though ``rtol * abs(ref)`` rounds up to one ulp."""
    u = float.fromhex("0x0.0000000000001p-1022")
    assert _declared_pair(tmp_path, 9000000000000 * u, 9000000000001 * u) == "DIFFERENT"


def test_a_change_just_inside_the_tolerance_passes_at_a_normal_magnitude(tmp_path):
    ref = 1.0
    new = ref + 450 * 2.0 ** -52                        # 450 ulp = 9.99e-14 < 1e-13
    assert _declared_pair(tmp_path, ref, new) == "identical"


def test_a_change_just_outside_the_tolerance_fails_at_a_normal_magnitude(tmp_path):
    new = 1.0 + 451 * 2.0 ** -52                        # 451 ulp = 1.0015e-13 > 1e-13
    assert _declared_pair(tmp_path, 1.0, new) == "DIFFERENT"


def test_a_zero_reference_requires_exactly_zero(tmp_path):
    assert _declared_pair(tmp_path, 0.0, 5e-324) == "DIFFERENT"
    assert _declared_pair(tmp_path, 0.0, 0.0) == "identical"


def test_changelog_notes_the_low_order_watson_correction():
    unreleased = (HERE.parent / "CHANGELOG.md").read_text().split("## [Unreleased]", 1)[1].split("\n## ", 1)[0]
    assert "`kappa = 0.5`, `l = 8`" in unreleased
    assert "2.19e-7 relative" in unreleased


# ------------------------------------------------------------------------------------------------ the committed file
def _declared_all():
    return parity.load_declared(REFERENCE / "declared_changes.json")


def _declared():
    """The declared Watson entries of ``GROUP``: the file also declares the pathway entries of ``g04_epg`` (below)."""
    rtol, reasons, committed = _declared_all()
    return rtol, {gk: reason for gk, reason in reasons.items() if gk[0] == GROUP}, committed


def test_every_declared_change_is_a_watson_entry_of_the_orientation_group_with_a_reason():
    _, reasons, committed = _declared()
    assert committed == REFERENCE
    assert len(reasons) == 34
    assert {g for g, _ in reasons} == {GROUP}
    assert all(k.startswith(("watson_zonal_ratios/", "watson_sh/")) for _, k in reasons)
    assert all(len(r.splitlines()) == 1 for r in reasons.values())


# ------------------------------------------------------------------------------------------------ the criterion
MUS = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.3, -0.4, 0.5), (-2.0, 1.0, 0.5)]   # as in tests/parity_move/calls.py


def _oracle():
    assert hashlib.sha256(ORACLE.read_bytes()).hexdigest() == ORACLE_SHA256
    d = json.loads(ORACLE.read_text())
    ratios = {float(k): np.array([float(x) for x in v]) for k, v in d["ratios"].items()}
    assert hashlib.sha256(LARGE_ORACLE.read_bytes()).hexdigest() == LARGE_ORACLE_SHA256
    large = json.loads(LARGE_ORACLE.read_text())["ratios"]
    # the entries above 700 (701, 1000, 2000), to l = 16 like the others
    ratios.update({float(k): np.array([float(x) for x in large[k][:9]]) for k in ("701.0", "1000.0", "2000.0")})
    return ratios


def _expected(key, ratios):
    """The 80-digit (50-digit above 700) expectation of a declared key: the ratios, or the unchanged harmonics times the ratios."""
    parts = key.split("/")
    if parts[0] == "watson_zonal_ratios":
        kappa, l_max = float(parts[1]), int(parts[2])
        return ratios[kappa][: l_max // 2 + 1]
    i = int(parts[1])
    kappa, l_max = (7.0, 12) if parts[2] == "l12" else (float(parts[2]), 8)
    mu = np.array(MUS[i])
    y = real_sh(l_max, (mu / np.linalg.norm(mu))[None, :])[0]
    return y * np.repeat(ratios[kappa][: l_max // 2 + 1], [2 * l + 1 for l in range(0, l_max + 1, 2)])


def _call(key):
    parts = key.split("/")
    if parts[0] == "watson_zonal_ratios":
        return watson_zonal_ratios(float(parts[1]), int(parts[2]))
    kappa, l_max = (7.0, 12) if parts[2] == "l12" else (float(parts[2]), 8)
    return watson_sh(np.array(MUS[int(parts[1])]), kappa, l_max=l_max)


def _max_relative_error(value, expected):
    nonzero = expected != 0
    assert np.array_equal(value[~nonzero], expected[~nonzero])                  # a zero stays exactly zero
    return float(np.max(np.abs(value[nonzero] - expected[nonzero]) / np.abs(expected[nonzero])))


def test_the_oracle_is_the_committed_file():
    ratios = _oracle()
    assert sorted(ratios) == [0.5, 2.0, 7.0, 16.0, 128.0, 699.0, 701.0, 1000.0, 2000.0]
    assert all(len(r) == 9 and r[0] == 1.0 for r in ratios.values())


def test_the_committed_reference_of_every_declared_entry_is_within_the_ceiling_of_the_80_digit_reference():
    ratios = _oracle()
    _, reasons, _ = _declared()
    arrays = parity._load(REFERENCE, GROUP)["arrays"]
    errors = {k: _max_relative_error(arrays[k], _expected(k, ratios)) for _, k in reasons}
    assert max(errors.values()) <= CEILING, errors


def test_the_code_on_every_declared_entry_is_within_the_ceiling_of_the_80_digit_reference():
    ratios = _oracle()
    _, reasons, _ = _declared()
    errors = {k: _max_relative_error(_call(k), _expected(k, ratios)) for _, k in reasons}
    assert max(errors.values()) <= CEILING, errors


def test_the_code_agrees_with_the_committed_reference_to_the_declared_tolerance():
    rtol, reasons, _ = _declared()
    arrays = parity._load(REFERENCE, GROUP)["arrays"]
    for _, k in reasons:
        np.testing.assert_allclose(_call(k), arrays[k], rtol=rtol, atol=0.0, err_msg=k)


def test_the_declared_pathway_entries_are_the_two_arrays_of_the_one_schedule_the_repair_moves():
    """The recorded per-readout counts and sums of ``eta`` of the schedule whose pathways the repair of the branch out of a
    stored state at order zero changes: declared with a reason, and the committed reference holds the repaired values."""
    rtol, reasons, committed = _declared_all()
    others = {gk: r for gk, r in reasons.items() if gk[0] == "g04_epg" and not gk[1].endswith("/eps_P")}
    assert set(others) == {("g04_epg", "hand/count_by_readout"), ("g04_epg", "hand/eta_sum_by_readout")}
    assert all(len(r.splitlines()) == 1 and "branches into F+ alone" in r for r in others.values())
    spec = importlib.util.spec_from_file_location("parity_calls", PARITY_DIR / "calls.py")
    calls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calls)
    from dmipy_analytic import epg
    now = calls.g04_epg(epg)
    arrays = parity._load(committed, "g04_epg")["arrays"]
    for _, key in others:
        np.testing.assert_allclose(now[key], arrays[key], rtol=rtol, atol=0.0, err_msg=key)
    assert list(now["hand/count_by_readout"]) == [0.0, 2.0]     # none reaches order zero at the first readout, two at the second


def test_the_declared_signs_are_those_of_the_pathways_that_wind_through_order_zero():
    """The other declared entries of that group: the ``eps_P`` of 46 of its 87 pathways, all for one reason, and the committed
    reference holds the signs that add up with the windings (the magnitudes are those of ``chi_perp``, which did not move)."""
    rtol, reasons, committed = _declared_all()
    signs = {key: r for (group, key), r in reasons.items() if group == "g04_epg" and key.endswith("/eps_P")}
    assert len(signs) == 46 and len(set(signs.values())) == 1 and "winds through order zero" in next(iter(signs.values()))
    arrays = parity._load(committed, "g04_epg")["arrays"]
    trains = [key for key in signs if key.startswith("cpmg")]          # every interval winds one order: the signs alone add up
    assert len(trains) >= 20
    for key in signs:
        np.testing.assert_array_equal(np.abs(arrays[key]), arrays[key.replace("eps_P", "chi_perp")])
    for key in trains:
        assert arrays[key].sum() == 0.0
