"""The CI lanes split the tests without dropping one: the `slow` tests run once, the lanes run in parallel.

Read from the workflow and pyproject texts and from the marks of the test files (the style of test_ci_timings.py):

* every `slow` mark sits on a test that exactly one lane runs: the `jax` lane (every extra installed), which runs
  the whole selection; each other pytest invocation deselects them with `-m "not slow"`, and says in a comment why;
* the grid of the permeable-shell study is one case per geometry and kappa, under its one function name;
* every invocation runs its tests in parallel (`-n 4 --dist loadgroup`, pytest-xdist) with one BLAS thread per
  worker; pytest-xdist belongs to the `test` extra and never to the package's dependencies;
* every job time limit names where its number comes from.
"""
import ast
import itertools
import re
import shlex
from pathlib import Path

from tests.test_ci_timings import REPO_ROOT, WORKFLOWS_DIR, _parse_workflow

TESTS_DIR = REPO_ROOT / "tests"
WORKFLOW = (WORKFLOWS_DIR / "tests.yml").read_text(encoding="utf-8")
PYPROJECT = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
FULL_LANE = "jax"
GRID_FILE = "test_permeable_shell_sgp.py"
GRID_TEST = "test_full_requested_grid"


# ------------------------------------------------------------------------------------------- the texts

def _lines(job: dict, text: str) -> list[str]:
    return text.splitlines()[job["lo"] - 1: job["hi"] - 1]


def _invocations(text: str):
    """(job, invocation tokens) of every pytest invocation of a workflow text, with the job's own data."""
    for job in _parse_workflow(text):
        for invocation in job["invocations"]:
            yield job, invocation, shlex.split(invocation["command"])


def _deselects_slow(tokens: list[str]) -> bool:
    return any(a == "-m" and b == "not slow" for a, b in zip(tokens, tokens[1:]))


def _restricts_the_selection(tokens: list[str]) -> bool:
    """An option that drops tests from a run: a mark expression, a keyword, a deselection, an ignored path."""
    return any(t in ("-m", "-k") or t.startswith(("--deselect", "--ignore", "-m=", "-k=")) for t in tokens)


def _option(tokens: list[str], name: str):
    for i, token in enumerate(tokens):
        if token == name and i + 1 < len(tokens):
            return tokens[i + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return None


def lane_findings(text: str, name: str = "tests.yml") -> list[str]:
    """The lane rules of a workflow text."""
    findings = []
    full = []
    for job, invocation, tokens in _invocations(text):
        where = f"{name}:{invocation['line']}: job '{job['name']}'"
        if _deselects_slow(tokens):
            if job["name"] == FULL_LANE:
                findings.append(f"{where} deselects the slow tests: no lane would run them")
            above = text.splitlines()[max(0, invocation["line"] - 4): invocation["line"] - 1]
            if not any(line.strip().startswith("#") and "slow" in line and "once" in line for line in above):
                findings.append(f"{where} deselects the slow tests without a comment line saying why (slow, once)")
        else:
            full.append((job, invocation, tokens))
            if job["name"] != FULL_LANE:
                findings.append(f"{where} runs the slow tests outside the {FULL_LANE} lane: they would run twice")
            if _restricts_the_selection(tokens):
                findings.append(f"{where} restricts the selection of the lane that runs the slow tests")
            if job["matrix_keys"]:
                findings.append(f"{where} runs the slow tests once per matrix entry")
            if not any("jax" in line and "pip install" in line for line in _lines(job, text)):
                findings.append(f"{where} runs the slow tests without the jax extra installed")
        if _option(tokens, "-n") != "4":
            findings.append(f"{where} does not run its tests on four workers (-n 4)")
        if _option(tokens, "--dist") != "loadgroup":
            findings.append(f"{where} does not use --dist loadgroup (a split case and an xdist_group both hold)")
        env = "\n".join(_lines(job, text))
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            if not re.search(rf'^\s+{variable}:\s*"?1"?\s*(#.*)?$', env, flags=re.M):
                findings.append(f"{where} does not set {variable}: 1 for its job")
    if len(full) != 1:
        findings.append(f"{name}: {len(full)} invocations run the slow tests; exactly one must")
    return findings


def timeout_findings(text: str, name: str = "tests.yml") -> list[str]:
    """Every pytest job's time limit carries the origin of its number in a comment."""
    findings = []
    lines = text.splitlines()
    for job in _parse_workflow(text):
        if job["timeout"] is None or not job["invocations"]:
            continue
        lineno, _value = job["timeout"]
        comment = lines[lineno - 1].partition("#")[2]
        if "measured" not in comment or not re.search(r"\d", comment):
            findings.append(f"{name}:{lineno}: job '{job['name']}' time limit names no measurement")
    return findings


# ------------------------------------------------------------------------------------------- marks

def _is_slow_mark(node: ast.AST) -> bool:
    """`pytest.mark.slow`, bare or called, anywhere in the node's subtree."""
    return any(isinstance(n, ast.Attribute) and n.attr == "slow" and isinstance(n.value, ast.Attribute)
               and n.value.attr == "mark" for n in ast.walk(node))


def slow_marked_tests() -> list[str]:
    """`file::function` of every test function with a slow mark on it (a decorator), and of every function of a module
    marked by `pytestmark`; a mark inside a parameter list (`pytest.param(..., marks=...)`) counts for its function."""
    found = []
    for path in sorted(TESTS_DIR.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_marked = any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "pytestmark" for t in n.targets)
                            and _is_slow_mark(n) for n in tree.body)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                if module_marked or any(_is_slow_mark(d) for d in node.decorator_list):
                    found.append(f"{path.relative_to(TESTS_DIR).as_posix()}::{node.name}")
    return found


def _parametrize_values(path: Path, function: str) -> dict[str, list]:
    """argname -> the literal values of the function's `parametrize` decorators, names resolved in the module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                names[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for decorator in node.decorator_list:
                if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                        and decorator.func.attr == "parametrize"):
                    argname, values = decorator.args
                    values = names[values.id] if isinstance(values, ast.Name) else ast.literal_eval(values)
                    out[ast.literal_eval(argname)] = list(values)
    return out


# ------------------------------------------------------------------------------------------- the real files

def test_the_slow_tests_run_in_exactly_one_lane_and_the_others_deselect_them():
    assert lane_findings(WORKFLOW) == []


def test_slow_marks_have_not_fallen_away():
    """The lane rule above is empty without a slow test: the grid, the refinement tables and the matrix method's."""
    marked = slow_marked_tests()
    assert f"{GRID_FILE}::{GRID_TEST}" in marked
    assert "test_permeable_shell.py::test_the_refinement_tables_of_a_permeable_pore_under_a_strong_gradient" in marked
    assert "restricted/test_matrix_method.py::test_nowoe_wide_pores_match_refined_reference" in marked
    assert "restricted/test_matrix_method.py::test_one_direction_at_an_angle_equals_the_one_axis_value_of_a_large_pore" in marked
    assert "pytest.mark.slow" in (TESTS_DIR / "restricted" / "test_matrix_method.py").read_text(encoding="utf-8")


def test_the_full_grid_is_one_case_per_geometry_and_kappa_under_its_one_name():
    values = _parametrize_values(TESTS_DIR / GRID_FILE, GRID_TEST)
    assert sorted(values) == ["geometry", "kappa"]
    assert sorted(values["geometry"]) == ["cylinder", "sphere"]
    assert sorted(values["kappa"]) == [1e-5, 1e-4, 1e-3]
    cases = set(itertools.product(values["geometry"], values["kappa"]))
    assert len(cases) == 6                                    # 6 cases of 6 rows: the 36 rows of the study
    source = (TESTS_DIR / GRID_FILE).read_text(encoding="utf-8")
    assert source.count(f"def {GRID_TEST}(") == 1
    assert f"{GRID_FILE}::{GRID_TEST}" in slow_marked_tests()


def test_every_job_time_limit_names_its_measurement():
    assert timeout_findings(WORKFLOW) == []


def test_xdist_is_a_test_extra_and_no_dependency_of_the_package():
    extras = re.search(r"^test\s*=\s*\[(.*?)\]", PYPROJECT, flags=re.M | re.S).group(1)
    dependencies = re.search(r"^dependencies\s*=\s*\[(.*?)\]", PYPROJECT, flags=re.M | re.S).group(1)
    assert "pytest-xdist" in extras
    assert "xdist" not in dependencies
    assert 'pip install -e ".[test]"' in WORKFLOW and 'pip install -e ".[test,jax]"' in WORKFLOW
    assert "xdist_group" in PYPROJECT                         # the mark is registered, so no lane warns on it


# ------------------------------------------------------------------------------------------- faults

CORRECT = """\
jobs:
  test:
    timeout-minutes: 20  # measured 9 min
    env:
      OMP_NUM_THREADS: "1"
      OPENBLAS_NUM_THREADS: "1"
    strategy:
      matrix:
        python-version: ["3.10", "3.12"]
    steps:
      - name: Install
        run: pip install -e ".[test]"
      - name: Test
        # the slow tests run once per change, in the jax lane
        run: pytest -v -n 4 --dist loadgroup -m "not slow" --junitxml=junit-test.xml
  jax:
    timeout-minutes: 30  # measured 14 min
    env:
      OMP_NUM_THREADS: "1"
      OPENBLAS_NUM_THREADS: "1"
    steps:
      - name: Install
        run: pip install -e ".[test,jax]"
      - name: Test
        run: pytest -v -n 4 --dist loadgroup --junitxml=junit-jax.xml
"""


def _fault(old: str, new: str) -> list[str]:
    assert old in CORRECT
    return lane_findings(CORRECT.replace(old, new))


def test_the_model_workflow_holds_every_lane_rule():
    assert lane_findings(CORRECT) == []
    assert timeout_findings(CORRECT) == []


def test_fault_the_jax_lane_deselecting_slow_leaves_no_lane_for_them():
    findings = _fault("pytest -v -n 4 --dist loadgroup --junitxml=junit-jax.xml",
                      'pytest -v -n 4 --dist loadgroup -m "not slow" --junitxml=junit-jax.xml')
    assert any("deselects the slow tests: no lane" in f for f in findings)
    assert any("0 invocations run the slow tests" in f for f in findings)


def test_fault_a_version_lane_running_slow_runs_them_twice():
    findings = _fault(' -m "not slow" --junitxml=junit-test.xml', " --junitxml=junit-test.xml")
    assert any("outside the jax lane" in f for f in findings) and any("once per matrix" in f for f in findings)
    assert any("2 invocations run the slow tests" in f for f in findings)


def test_fault_the_jax_lane_restricting_its_selection_drops_tests():
    assert any("restricts the selection" in f for f in
               _fault("pytest -v -n 4 --dist loadgroup --junitxml=junit-jax.xml",
                      "pytest -v -n 4 --dist loadgroup -k grid --junitxml=junit-jax.xml"))


def test_fault_the_deselection_without_its_reason_is_reported():
    assert any("without a comment line" in f for f in
               _fault("        # the slow tests run once per change, in the jax lane\n", ""))


def test_fault_a_lane_without_workers_or_with_threads_unset_is_reported():
    assert any("-n 4" in f for f in _fault("pytest -v -n 4 --dist loadgroup -m", "pytest -v -m"))
    assert any("--dist loadgroup" in f for f in _fault("-n 4 --dist loadgroup --junitxml=junit-jax", "-n 4 --junitxml=junit-jax"))
    assert any("OPENBLAS_NUM_THREADS" in f for f in _fault('      OPENBLAS_NUM_THREADS: "1"\n    steps:',
                                                            "    steps:"))


def test_fault_a_time_limit_without_its_measurement_is_reported():
    text = CORRECT.replace("timeout-minutes: 30  # measured 14 min", "timeout-minutes: 30")
    assert len(timeout_findings(text)) == 1
