"""``dmipy_analytic.jax`` mirrors the numpy modules: every module of forms has its twin module at the same path (the
constants and the private helpers have none, nor have the finite-volume reference, a float64 oracle built on dense
eigendecompositions, the harmonic well of ``confined``, nor the ellipsoid
and the layered pore, whose degree and number of modes follow the asked accuracy)."""
from pathlib import Path

import dmipy_analytic

ROOT = Path(dmipy_analytic.__file__).parent
WITHOUT_TWIN = {"__init__.py", "constants.py", "_extras.py", "permeable_shell.py", "confined.py",
                "restricted/ellipsoid.py", "nested_walls.py", "_nested_radial.py", "_strang.py",
                "restricted/_shared_steps.py", "_modal_steps.py"}


def _modules(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*.py")}


def test_every_module_of_forms_has_its_jax_twin_module():
    numpy_side = {m for m in _modules(ROOT) if not m.startswith("jax/") and m not in WITHOUT_TWIN}
    jax_side = {m.removeprefix("jax/") for m in _modules(ROOT) if m.startswith("jax/")}
    assert numpy_side - jax_side == set()
    assert jax_side - numpy_side - {"__init__.py"} == set()


def test_the_package_holds_the_listed_modules_and_no_other():
    """A new module is a decision: it is added to the list by hand, in the same change."""
    listed = (Path(__file__).parent / "modules.txt").read_text().split()
    assert sorted(_modules(ROOT)) == listed
