"""A graded, body-fitted triangle mesh of a square cell, periodic in x and y, holding circular walls.

This is the geometry half of :class:`dmipy_analytic.bloch_torrey_2d.BlochTorrey2D`. Nothing here is random and nothing
comes from a simulator: the mesh is a function of the circles and four numbers.

**Method.** (1) The wall of each circle carries nodes ON the circle, spaced by the local gap: at a point ``p`` of a wall
the spacing is ``min(tile, gap(p) / gap_tiles) / refine``, where ``gap(p)`` is the distance from ``p`` to the nearest
OTHER wall (an image of the circle itself included), so the wall is cut into at least ``gap_tiles * refine`` tiles
across the narrowest channel it bounds. The nodes are placed at equal steps of the integral of ``1 / spacing`` along the
arc. The chords of the polygon lie inside the circle by at most ``h^2 / (8 R)`` and the polygon's length and area differ
from the circle's by ``O(h^2)``: the wall is not a staircase and its error is of the same second order as the tiles'.
(2) The interior is filled by Delaunay refinement: a triangle whose circumradius exceeds 0.7 of the size wanted at its
circumcentre gets that circumcentre as a new node (a maximal set per round, never closer than 0.6 of the size to another
new node, nor than half the wall spacing to a wall). The size wanted is ``min(tile, min_p (spacing(p) + grade |x - p|))
/ refine`` over the wall nodes ``p``: the tiles grow with ``grade`` from the narrowest gap to ``tile`` far from any gap.
(3) The cell is periodic: the nodes live in ``[0, L)^2`` and the triangulation is taken of them and their images within a
margin (at least a few tiles, and widened to twice the largest empty disc among the nodes, so that a lone circle in
a roomy cell, with no node in the void around it, is triangulated as it would be alone); a triangle is kept when its centroid is in the cell, and its nodes are identified with their owners. The
triangulation of the torus has ``2 n_nodes`` triangles. (4) A triangle's region (water outside every circle, or inside
circle ``j``) comes from the connected components of the triangles across edges that are not wall chords, so a triangle
is never classed by a centroid test near a wall; a wall chord that the triangulation does not hold is split and the
mesh retaken.

Lengths are in metres; the mesh is built internally in units of the median radius.
"""
import numpy as np

__all__ = ["CellMesh", "build_cell_mesh"]

_RADIUS_FRACTION = 0.7          # a triangle is refined while its circumradius exceeds this fraction of the wanted size
_SPACING_FRACTION = 0.6         # new nodes of one round keep this fraction of the wanted size apart
_MAX_ROUNDS = 60


class CellMesh:
    """A periodic triangle mesh of the square cell ``[0, L)^2`` with circular walls.

    Attributes
    ----------
    points : ndarray (n_nodes, 2)
        Node coordinates, m, in ``[0, L)`` (the cell's lower corner is the origin).
    triangles : ndarray (n_tri, 3)
        Node indices (owners: a triangle across a seam refers to the nodes on the other side).
    shift : ndarray (n_tri, 3, 2) of int8
        For each triangle vertex, the lattice image of the node that the triangle actually uses, in cell units; the
        coordinates of the triangle are ``points[triangles] + shift * L`` (a triangle across the seam is whole).
    region : ndarray (n_tri,) of int
        ``-1`` for water outside every circle, ``j`` for inside circle ``j``.
    L : float
        The side of the cell, m.
    centers, radii : ndarray
        The circles (centres wrapped into the cell), m.
    wall_nodes : list of ndarray
        The node indices of each circle's wall, in order of angle.
    """

    def __init__(self, points, triangles, shift, region, L, centers, radii, wall_nodes):
        self.points = points
        self.triangles = triangles
        self.shift = shift
        self.region = region
        self.L = L
        self.centers = centers
        self.radii = radii
        self.wall_nodes = wall_nodes

    @property
    def n_nodes(self):
        return len(self.points)

    def triangle_coordinates(self):
        """The vertices of every triangle, m, shape ``(n_tri, 3, 2)``, the triangles across the seams whole."""
        return self.points[self.triangles] + self.shift * self.L

    def areas(self):
        """The signed area of every triangle (positive: counter-clockwise)."""
        t = self.triangle_coordinates()
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _tree_images(centers, radii, L):
    """The circles and their eight periodic images, with the index of the original of each."""
    from scipy.spatial import cKDTree
    sh = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], float) * L
    pts = (centers[None, :, :] + sh[:, None, :]).reshape(-1, 2)
    own = np.tile(np.arange(len(centers)), len(sh))
    return cKDTree(pts), pts, own, np.tile(radii, len(sh))


def _wall_gap(points, circle, tree_info, k_near):
    """Distance from each of ``points`` (on circle number ``circle``) to the nearest other wall, images included: the
    walls of every circle and image except the circle's own zero-shift copy."""
    tree, pts, own, rad = tree_info
    n_img = 9
    self_idx = 4 * (len(pts) // n_img) + circle                       # the zero-shift copy sits in the middle block
    d, ii = tree.query(points, k=min(k_near, len(pts)))
    gap = d - rad[ii]
    gap = np.where(ii == self_idx, np.inf, gap)
    return gap.min(axis=1)


def _spacing_on_walls(centers, radii, L, tile, gap_tiles, refine, use_gap, theta_per_h):
    """Per circle: the angles of its nodes, placed at equal steps of the integral of 1/spacing along the arc."""
    tree_info = _tree_images(centers, radii, L) if len(centers) else None
    h_top = tile / refine
    k_near = 14
    thetas = []
    for i in range(len(centers)):
        r = radii[i]
        n_s = int(min(40000, max(512, np.ceil(2 * np.pi * r / (h_top / theta_per_h)))))
        for _ in range(2):                                          # a second pass, finer, where the gap is the narrowest
            th = (np.arange(n_s) + 0.5) * (2 * np.pi / n_s)
            p = centers[i] + r * np.stack([np.cos(th), np.sin(th)], 1)
            if use_gap:
                g = _wall_gap(p, i, tree_info, k_near)
                if not np.all(g > 0):
                    raise ValueError(f"circle {i} overlaps or touches another one (a gap of {float(g.min())!r} m): "
                                     "the walls must not touch")
                h = np.minimum(h_top, g / (gap_tiles * refine))
            else:
                h = np.full(n_s, h_top)
            need = int(np.ceil(2 * np.pi * r / (0.2 * h.min())))
            if need <= n_s or n_s >= 40000:
                break
            n_s = min(40000, need)
        ds = r * (2 * np.pi / n_s)
        cum = np.concatenate([[0.0], np.cumsum(ds / h)])
        n_nodes = max(int(np.ceil(cum[-1])), 8)
        targets = np.arange(n_nodes) * (cum[-1] / n_nodes)
        edges = np.concatenate([[0.0], th + np.pi / n_s])             # angle at the cum entries
        thetas.append(np.interp(targets, cum, edges))
    return thetas, tree_info


def _wall_arrays(centers, radii, thetas):
    pts = [np.zeros((0, 2))]
    owner = [np.zeros(0, int)]
    for i, th in enumerate(thetas):
        pts.append(centers[i] + radii[i] * np.stack([np.cos(th), np.sin(th)], 1))
        owner.append(np.full(len(th), i))
    return np.concatenate(pts), np.concatenate(owner)


def _padded(points, L, margin):
    """The points and their images within ``margin`` of the cell, with the owner index and the lattice shift."""
    n = len(points)
    reach = int(np.ceil(margin / L))
    out = [points]
    own = [np.arange(n)]
    sh = [np.zeros((n, 2), np.int8)]
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            if i == 0 and j == 0:
                continue
            q = points + np.array([i, j]) * L
            keep = np.all((q > -margin) & (q < L + margin), axis=1)
            out.append(q[keep])
            own.append(np.nonzero(keep)[0])
            sh.append(np.tile(np.array([i, j], np.int8), (int(keep.sum()), 1)))
    return np.concatenate(out), np.concatenate(own), np.concatenate(sh)


def _emptiness_margin(points, L, margin):
    """``margin`` widened to follow the emptiness: the periodic images must reach past the largest empty disc among
    ``points`` (a circle's wall alone, in a cell that is mostly void, leaves triangles as wide as the void). The
    largest distance from a point of a lattice over the cell to the nearest node, plus the lattice step, bounds the
    radius of an empty disc; twice that is kept, and never more than two cells."""
    from scipy.spatial import cKDTree
    n = int(min(96, max(16, np.ceil(L / max(margin, 1e-9)) * 8)))
    step = L / n
    g = (np.arange(n) + 0.5) * step
    gx, gy = np.meshgrid(g, g)
    tree = cKDTree(np.mod(points, L), boxsize=L)
    d, _ = tree.query(np.stack([gx.ravel(), gy.ravel()], 1), k=1)
    return float(min(max(margin, 2.0 * (d.max() + step)), 2.0 * L))


def _triangulate(points, L, margin):
    """The periodic Delaunay triangulation: triangles with their centroid in the cell, as owner indices, the lattice
    shift of every vertex relative to its owner, and the circumcentres."""
    from scipy.spatial import Delaunay
    margin = _emptiness_margin(points, L, margin)
    # a fixed tiny displacement of the owners (the images move with them) breaks the exact ties of a symmetric cell
    # (four co-circular nodes) the same way in every image; the mesh keeps the undisplaced coordinates
    jitter = np.random.default_rng(7).uniform(-1.0, 1.0, points.shape) * 1e-9 * L
    pad, own, sh = _padded(points + jitter, L, margin)
    tri = Delaunay(pad).simplices
    cen = pad[tri].mean(axis=1)
    keep = np.all((cen >= 0) & (cen < L), axis=1)
    tri = tri[keep]
    return own[tri], sh[tri], pad[tri]


def _circumcentres(tp):
    a, b, c = tp[:, 0], tp[:, 1], tp[:, 2]
    ba, ca = b - a, c - a
    d = 2 * (ba[:, 0] * ca[:, 1] - ba[:, 1] * ca[:, 0])
    d = np.where(d == 0, np.inf, d)
    b2 = (ba ** 2).sum(1)
    c2 = (ca ** 2).sum(1)
    ux = (ca[:, 1] * b2 - ba[:, 1] * c2) / d
    uy = (ba[:, 0] * c2 - ca[:, 0] * b2) / d
    return a + np.stack([ux, uy], 1), np.hypot(ux, uy)


def _in_circle(x, centers_tree):
    """Circle index containing each point (``-1`` for none), by the periodic minimum image."""
    if centers_tree is None:
        return np.full(len(x), -1)
    tree, pts, own, rad = centers_tree
    d, ii = tree.query(x, k=min(3, len(pts)))
    inside = d < rad[ii]
    first = np.argmax(inside, axis=1)
    hit = inside.any(axis=1)
    return np.where(hit, own[ii[np.arange(len(x)), first]], -1)


def _wanted_size(x, wall_tree, wall_h, tile_top, grade, k=6):
    k = min(k, wall_tree.n)
    d, ii = wall_tree.query(x, k=k)
    if k == 1:
        return np.minimum(tile_top, wall_h[ii] + grade * d)
    return np.minimum(tile_top, (wall_h[ii] + grade * d).min(axis=1))


def _independent(cand, size, top, rng_key):
    """Indices of a subset of the candidates, no two closer than ``_SPACING_FRACTION`` of the size wanted (taken per
    dyadic class of size; of two candidates within reach, the one with the larger key wins)."""
    from scipy.spatial import cKDTree
    keep = np.zeros(len(cand), bool)
    cls = np.floor(np.log2(top / size)).astype(int)
    for c in np.unique(cls):
        idx = np.nonzero(cls == c)[0]
        if len(idx) == 1:
            keep[idx] = True
            continue
        r = _SPACING_FRACTION * top / 2.0 ** c / 1.0
        tr = cKDTree(cand[idx])
        pairs = tr.query_pairs(r, output_type="ndarray")
        lose = np.zeros(len(idx), bool)
        if len(pairs):
            ki, kj = rng_key[idx[pairs[:, 0]]], rng_key[idx[pairs[:, 1]]]
            lose[pairs[ki < kj, 0]] = True
            lose[pairs[ki >= kj, 1]] = True
        keep[idx[~lose]] = True
    return np.nonzero(keep)[0]


def build_cell_mesh(L, centers, radii, *, region="outside", tile, gap_tiles=2.0, grade=0.35, refine=1.0,
                    max_nodes=40_000_000):
    """The graded periodic mesh of a square cell of side ``L`` (m) holding circles.

    Parameters
    ----------
    L : float
        Side of the cell, m. The cell is ``[x0, x0 + L) x [y0, y0 + L)``; ``centers`` are given in the cell's own
        frame, any image (they are wrapped).
    centers, radii : array_like
        The circles' centres ``(n, 2)`` and radii ``(n,)``, m. Circles must not overlap or touch.
    region : {"outside", "inside", "both"}
        Which water is meshed. The wall spacing follows the gaps unless ``region == "inside"``.
    tile : float
        The largest tile edge wanted far from every gap, m (at ``refine = 1``).
    gap_tiles : float
        The tiles across the narrowest gap at ``refine = 1``.
    grade : float
        The growth of the tile with the distance from a wall: the size wanted rises by ``grade`` per unit length.
    refine : float
        Every size is divided by this: ``refine = 2`` halves every tile.
    """
    if region not in ("outside", "inside", "both"):
        raise ValueError(f"region is 'outside', 'inside' or 'both', not {region!r}")
    centers = np.asarray(centers, float).reshape(-1, 2)
    radii = np.asarray(radii, float).ravel()
    if len(centers) != len(radii):
        raise ValueError("centers (n, 2) and radii (n,) must have the same length")
    if tile <= 0 or gap_tiles <= 0 or grade <= 0 or refine <= 0:
        raise ValueError("tile, gap_tiles, grade and refine are positive")
    from scipy.spatial import cKDTree
    unit = float(np.median(radii)) if len(radii) else L / 8.0
    Lu = L / unit
    cen = (centers / unit) % Lu
    rad = radii / unit
    tile_u = tile / unit
    use_gap = region != "inside"
    thetas, tree_info = _spacing_on_walls(cen, rad, Lu, tile_u, gap_tiles, refine, use_gap, theta_per_h=4.0)
    if len(cen) == 0:
        tree_info = None
    h_top = tile_u / refine
    for _ in range(8):                                               # until every wall chord is an edge
        wall_pts, wall_own = _wall_arrays(cen, rad, thetas)
        wall_pts = wall_pts % Lu
        n_wall = len(wall_pts)
        # the spacing on the walls (chord lengths, periodic), the sizing data for the interior
        start = np.concatenate([[0], np.cumsum([len(t) for t in thetas])]).astype(int)
        chord = np.empty(n_wall)
        for i, th in enumerate(thetas):
            nxt = np.roll(th, -1) + np.where(np.arange(len(th)) == len(th) - 1, 2 * np.pi, 0)
            chord[start[i]:start[i + 1]] = rad[i] * (nxt - th)
        # the local wall spacing: the larger of the two chords at a node, kept as the sizing data
        wall_h = np.maximum(chord, np.roll(chord, 1))
        wall_h[start[:-1]] = np.maximum(chord[start[:-1]], chord[start[1:] - 1])
        # a lone far-away node stands for "no wall" when there are no circles (the size wanted is then the top one)
        wall_tree = cKDTree(wall_pts if n_wall else np.full((1, 2), -1e6))
        if not n_wall:
            wall_h = np.full(1, 1e6)
        # an interior start: a hexagonal lattice of the top size, off the walls
        pts = _seed(Lu, h_top, cen, rad, tree_info, wall_tree, wall_h, grade, region)
        pts = _refine_interior(wall_pts, pts, Lu, cen, rad, tree_info, wall_tree, wall_h, h_top, grade, region,
                               max_nodes)
        allp = np.concatenate([wall_pts, pts])
        margin = 3.0 * max(h_top, 0.5) + 2.0 * h_top
        margin = min(margin, 3.0)
        tri, shift, tp = _triangulate(allp, Lu, margin)
        label, ok = _classify(tri, wall_pts, start, cen, rad, tree_info, Lu, shift, allp, n_wall)
        if ok is True:
            break
        # ok holds, per circle, the wall chords that are not edges: split them
        thetas = _split(thetas, ok)
    else:
        raise RuntimeError("could not make the wall chords edges of the triangulation")
    reg = label
    wall_nodes = [np.arange(start[i], start[i + 1]) for i in range(len(cen))]
    mesh = CellMesh(allp * unit, tri, shift, reg, L, cen * unit, rad * unit, wall_nodes)
    return mesh


def _seed(Lu, h_top, cen, rad, tree_info, wall_tree, wall_h, grade, region):
    """A hexagonal lattice of spacing ``h_top`` over the cell, minus what lies within half the wanted size of a wall or on
    the wrong side of it."""
    n_x = max(int(np.ceil(Lu / h_top)), 3)
    dx = Lu / n_x
    dy = dx * np.sqrt(3) / 2
    n_y = max(int(np.ceil(Lu / dy)), 3)
    dy = Lu / n_y
    ix, iy = np.meshgrid(np.arange(n_x), np.arange(n_y))
    x = (ix + 0.5 * (iy % 2)) * dx + 0.25 * dx
    y = iy * dy + 0.25 * dy
    p = np.stack([x.ravel(), y.ravel()], 1) % Lu
    return _admissible(p, cen, rad, tree_info, wall_tree, wall_h, h_top, grade, region)


def _admissible(p, cen, rad, tree_info, wall_tree, wall_h, h_top, grade, region):
    """The points that lie in the meshed water and keep half the wall spacing from the walls (the distance to the
    nearest wall node, a conservative surrogate for the distance to the chord)."""
    if len(p) == 0:
        return p
    d, ii = wall_tree.query(p, k=1)
    inc = _in_circle(p, tree_info)
    want = _wanted_size(p, wall_tree, wall_h, h_top, grade)
    good = d > 0.5 * np.minimum(want, 1.5 * wall_h[ii])
    if region == "outside":
        good &= inc == -1
    elif region == "inside":
        good &= inc >= 0
    return p[good]


def _refine_interior(wall_pts, pts, Lu, cen, rad, tree_info, wall_tree, wall_h, h_top, grade, region, max_nodes):
    rng = np.random.default_rng(12345)       # a fixed key for the order among competing new nodes: not a source of noise
    margin = min(3.0 * h_top + 1.0, 3.0)
    for _ in range(_MAX_ROUNDS):
        allp = np.concatenate([wall_pts, pts])
        tri, shift, tp = _triangulate(allp, Lu, margin)
        cc, R = _circumcentres(tp)
        c_in = _in_circle(np.mod(tp.mean(axis=1), Lu), tree_info)
        if region == "outside":
            live = c_in == -1
        elif region == "inside":
            live = c_in >= 0
        else:
            live = np.ones(len(R), bool)
        want = _wanted_size(cc, wall_tree, wall_h, h_top, grade)
        bad = live & (R > _RADIUS_FRACTION * want)
        if not bad.any():
            break
        cand = np.mod(cc[bad], Lu)
        cand_ok = _admissible(cand, cen, rad, tree_info, wall_tree, wall_h, h_top, grade, region)
        # keep the sizes of the admissible ones
        sz = _wanted_size(cand_ok, wall_tree, wall_h, h_top, grade)
        if len(cand_ok) == 0:
            break
        # drop candidates too close to existing nodes
        from scipy.spatial import cKDTree
        tr_all = cKDTree(allp)
        dist, _ = tr_all.query(cand_ok, k=1)
        far = dist > 0.45 * sz
        cand_ok, sz = cand_ok[far], sz[far]
        if len(cand_ok) == 0:
            break
        keyc = rng.random(len(cand_ok))
        pick = _independent(cand_ok, sz, h_top, keyc)
        pts = np.concatenate([pts, cand_ok[pick]])
        if len(pts) + len(wall_pts) > max_nodes:
            raise MemoryError(f"the mesh would exceed {max_nodes} nodes")
    return pts


def _classify(tri, wall_pts, start, cen, rad, tree_info, Lu, shift, allp, n_wall):
    """Label each triangle ``-1`` (outside every circle) or the circle it lies in, from the connected components across the
    non-wall edges. Returns ``(label, True)``, or ``(None, missing)`` with the wall chords that are not edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nt = len(tri)
    N = len(allp)
    # an edge is named by its two owner nodes and the lattice shift between them (two edges of a coarse periodic mesh
    # may join the same two owners across different seams)
    ea = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    eb = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    sa = np.concatenate([shift[:, 0], shift[:, 1], shift[:, 2]]).astype(np.int64)
    sb = np.concatenate([shift[:, 1], shift[:, 2], shift[:, 0]]).astype(np.int64)
    tid = np.tile(np.arange(nt), 3)
    swap = ea > eb
    lo = np.where(swap, eb, ea).astype(np.int64)
    hi = np.where(swap, ea, eb).astype(np.int64)
    ds = np.where(swap[:, None], sa - sb, sb - sa)                     # shift of the high node relative to the low one
    key = (lo * N + hi) * 289 + (ds[:, 0] + 8) * 17 + (ds[:, 1] + 8)
    wall_key = []
    for i in range(len(cen)):
        ids = np.arange(start[i], start[i + 1])
        nx = np.roll(ids, -1)
        l2, h2 = np.minimum(ids, nx), np.maximum(ids, nx)
        d = allp[h2] - allp[l2]
        sd = -np.rint(d / Lu).astype(np.int64)
        wall_key.append((l2.astype(np.int64) * N + h2) * 289 + (sd[:, 0] + 8) * 17 + (sd[:, 1] + 8))
    wall_key = np.concatenate(wall_key + [np.zeros(0, np.int64)])
    present = np.isin(wall_key, key)
    if not present.all():
        miss = wall_key[~present] // 289
        lo_m, hi_m = miss // N, miss % N
        circ = np.searchsorted(start, lo_m, side="right") - 1
        return None, (lo_m, hi_m, circ)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same = ks[1:] == ks[:-1]
    a = tid[order][:-1][same]
    b = tid[order][1:][same]
    kk = ks[:-1][same]
    cross = ~np.isin(kk, wall_key)
    a, b = a[cross], b[cross]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(nt, nt))
    n_comp, lab = connected_components(g, directed=False)
    if n_comp != len(cen) + 1:
        raise RuntimeError(f"the triangulation has {n_comp} regions, not {len(cen) + 1}: a wall chord is not an edge or "
                           "a circle is not closed")
    t = allp[tri] + shift * Lu
    cx = t.mean(axis=1)
    ar = np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))
    comp_label = np.empty(n_comp, int)
    for c in range(n_comp):
        idx = np.nonzero(lab == c)[0]
        j = idx[np.argmax(ar[idx])]
        comp_label[c] = _in_circle(np.mod(cx[j:j + 1], Lu), tree_info)[0]
    return comp_label[lab], True


def _split(thetas, missing):
    """Insert the midpoint angle into every wall chord that is not an edge of the triangulation."""
    lo, hi, circ = missing
    start = np.concatenate([[0], np.cumsum([len(t) for t in thetas])])
    out = [list(t) for t in thetas]
    add: dict[int, set[float]] = {}
    for a, b, c in zip(lo, hi, circ):
        k = int(a - start[c])
        n = len(thetas[c])
        k = k if b - a == 1 else n - 1                      # the chord that closes the circle
        t0 = thetas[c][k]
        t1 = thetas[c][(k + 1) % n] + (2 * np.pi if k == n - 1 else 0.0)
        add.setdefault(int(c), set()).add(0.5 * (t0 + t1))
    for c, angs in add.items():
        out[c] = sorted(np.mod(np.array(out[c] + list(angs)), 2 * np.pi))
    return [np.asarray(t) for t in out]
