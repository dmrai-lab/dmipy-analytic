"""The Neumann roots of the pores (the zeros of ``J_m'`` and of ``j_l'``) are found once, by
:func:`dmipy_analytic.restricted.matrix_method.cylinder_neumann_roots` and ``sphere_neumann_roots``; every form that
sums over them calls those, and no other module of the package solves for a root or tabulates one. The one exception is the
layered pore, whose roots are others (``OTHER_ROOTS``)."""
import pathlib
import re

import dmipy_analytic

ROOT_FINDERS = re.compile(r"\b(brentq|bisect|newton|fsolve|root_scalar|jn_zeros|jnp_zeros|jnyn_zeros)\b")

# The rates of concentric layers with diffusivities of their own and walls that leak: the roots of a condition matched through
# every wall, another one for every set of radii, diffusivities and permeabilities, which no table of the zeros of J_m' and
# j_l' holds. Only this finder in this module; without walls and with one diffusivity they are the table's (below).
OTHER_ROOTS = {"_nested_radial.py": "brentq"}


def test_only_the_matrix_method_solves_for_roots():
    package = pathlib.Path(dmipy_analytic.__file__).parent
    offenders = []
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package).as_posix()
        if relative == "restricted/matrix_method.py":
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if set(ROOT_FINDERS.findall(line)) - {OTHER_ROOTS.get(relative)}:
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_the_sphere_forms_sum_over_the_shared_roots():
    """The Callaghan series of the sphere and its Gaussian phase read the roots of ``sphere_neumann_roots``."""
    from dmipy_analytic.restricted import sphere
    from dmipy_analytic.restricted.matrix_method import sphere_neumann_roots
    import numpy as np
    alpha = sphere._callaghan_roots(6, 4)
    for l in range(4):
        assert np.array_equal(alpha[l], sphere_neumann_roots(l, 6))
    assert np.array_equal(sphere._gaussian_phase_roots(30), sphere_neumann_roots(1, 30))


def test_the_layered_pore_without_walls_has_the_shared_roots():
    """Layers of one diffusivity and no wall between them are the plain pore: their rates are the table's roots squared."""
    from dmipy_analytic.nested_walls import NestedWalls
    from dmipy_analytic.restricted.matrix_method import cylinder_neumann_roots, sphere_neumann_roots
    import numpy as np
    for geometry, table in (("cylinder", cylinder_neumann_roots), ("sphere", sphere_neumann_roots)):
        pore = NestedWalls(geometry, [(2e-6, 2e-9, None), (3e-6, 2e-9, None), (5e-6, 2e-9, None)], [np.inf, np.inf, 0.])
        block = pore._blocks[0][1]
        for degree in range(4):
            expected = table(degree, 6)**2
            cutoff = (expected[-2] + expected[-1]) / 2
            np.testing.assert_allclose(pore._rates(degree, block, cutoff), expected[:-1], rtol=1e-10, atol=1e-12)
