"""Locate possible mesh cells for public XYZ data rounded after bilinear interpolation.

Each leaf bounds a rectangle in the original two-dimensional parameter domain.
Componentwise bounds at its four corners enclose every point in a bilinear
image of that rectangle. The search tests all valid cells, including other
windings, and retains the entire feasible set up to a numerical guard.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from addendum.validate import require
from scipy.spatial import cKDTree

# Caller coordinates are native voxels. 1e-8 exceeds roundoff in these data
# (float64, coordinate magnitudes <1e5, at most 18 levels of bisection).
GUARD = 1e-8


class Leaves(NamedTuple):
    owner: np.ndarray
    cell: np.ndarray
    offsets: np.ndarray
    width: float
    corners: np.ndarray


def frame(a):
    """Bounds in each coordinate, keeping x, y, z separate."""
    return a.min(axis=-2), a.max(axis=-2)


def quad(a, r, c):
    return np.stack(
        (a[r, c], a[r, c + 1], a[r + 1, c], a[r + 1, c + 1]), axis=-2
    ).astype(np.float64, copy=False)


def bilinear(corners, d):
    p = np.asarray(d, dtype=np.float64)
    y, x = p[..., 0, None], p[..., 1, None]
    a, b, c, e = np.moveaxis(corners, -2, 0)
    return (1 - y) * ((1 - x) * a + x * b) + y * ((1 - x) * c + x * e)


def cells(grid, good, targets, radius, tile=32):
    """A sphere around each valid tile box, then per-quad interval tests."""
    good4 = good[1:, 1:] & good[:-1, 1:] & good[1:, :-1] & good[:-1, :-1]
    tree = cKDTree(targets)
    hits = []
    for row in range(0, grid.shape[0] - 1, tile):
        for col in range(0, grid.shape[1] - 1, tile):
            ok = good4[row : row + tile, col : col + tile]
            if not ok.any():
                continue
            corners = grid[row : row + tile + 1, col : col + tile + 1]
            vv = corners[good[row : row + tile + 1, col : col + tile + 1]]
            # Include partial tiles at the bottom and right.
            lo, hi = (
                vv.min(axis=0).astype(float) - radius,
                vv.max(axis=0).astype(float) + radius,
            )
            points = np.asarray(
                tree.query_ball_point(
                    (lo + hi) / 2, np.linalg.norm(hi - lo) / 2 + GUARD
                ),
                dtype=int,
            )
            if not points.size:
                continue
            q = targets[points]
            points = points[((q >= lo) & (q <= hi)).all(axis=1)]
            if not points.size:
                continue
            ir, ic = np.nonzero(ok)
            lo, hi = frame(quad(corners, ir, ic))
            for p in points:
                k = np.where(
                    ((lo - radius <= targets[p]) & (targets[p] <= hi + radius)).all(
                        axis=1
                    )
                )[0]
                if k.size:
                    hits.append(
                        np.stack((np.full_like(k, p), ir[k] + row, ic[k] + col), axis=1)
                    )
    if not hits:
        return np.empty((0, 3), int)
    return np.concatenate(hits, axis=0)


def children(v):
    a, b, c, d = np.moveaxis(v, 1, 0)
    u, w = (a + b) / 2, (c + d) / 2
    l, r = (a + c) / 2, (b + d) / 2
    z = (u + w) / 2
    return np.stack((a, u, l, z, u, b, z, r, l, z, c, w, z, r, w, d), axis=1).reshape(
        -1, 4, 3
    )


def locate(grid, good, targets, half=0.002, depth=14, tile=32, limit=1_500_000):
    require(
        grid.ndim == 3
        and grid.shape[-1] == 3
        and min(grid.shape[:2]) >= 2
        and good.shape == grid.shape[:2]
        and good.dtype == bool,
        "Invalid grid or mask",
    )
    require(
        targets.ndim == 2
        and targets.shape[1] == 3
        and len(targets) > 0
        and np.isfinite(targets).all(),
        "Invalid targets",
    )
    require(
        0 < half <= 1 and 0 <= depth <= 18 and 1 <= tile <= 256,
        "Invalid rounding width, depth or tile",
    )
    for row in range(0, len(grid), 64):
        coords = grid[row : row + 64][good[row : row + 64]]
        require(
            np.isfinite(coords).all() and np.all(np.abs(coords) < 1e5),
            "Unsupported coordinate range",
        )
    half += GUARD
    owner, r, c = cells(grid, good, targets, half, tile).T
    cell = np.stack((r, c), axis=1)
    v = quad(grid, r, c)
    d = np.zeros_like(cell, dtype=float)
    steps = np.array(((0, 0), (0, 1), (1, 0), (1, 1)), dtype=float)
    dx = 1.0
    for _ in range(depth):
        require(len(v) <= limit, "Too many inverse candidates")
        dx *= 0.5
        v = children(v)
        lo, hi = frame(v)
        q = targets[owner].repeat(4, axis=0)
        kept = np.where(((lo - half <= q) & (q <= hi + half)).all(axis=1))[0]
        k = kept // 4
        owner, cell, d, v = owner[k], cell[k], d[k] + dx * steps[kept % 4], v[kept]
    require(len(v) <= limit, "Too many inverse candidates")
    return Leaves(owner, cell, d, dx, v)


def subcorners(grid, ls):
    delta = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) * ls.width
    return bilinear(
        quad(grid, *ls.cell.T)[:, None, :, :],
        ls.offsets[:, None, :] + delta[None, :, :],
    )


def group_bounds(owners, lo, hi, n):
    low = np.full((n, lo.shape[-1]), np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, owners, lo)
    np.maximum.at(high, owners, hi)
    return low, high


def witnesses(leaves, targets, half=0.002, rounds=4, limit=300000):
    """Return one witnessed parameter per target. Missing a solution is an error.

    The enclosing leaves drive the analysis, not a preferred choice of witness.
    A witness lies strictly inside the rounding box, hence no tie convention.
    """
    ids, cell, d, dx, v = leaves
    uv = np.full((len(targets), 2), np.nan)
    xyz = np.full_like(targets, np.nan, dtype=float)
    for _ in range(rounds + 1):
        if not len(ids):
            break
        mid = v.mean(axis=1)
        errors = np.max(np.abs(mid - targets[ids]), axis=1)
        good = np.where(errors < half - GUARD)[0]
        pts, first = np.unique(ids[good], return_index=True)
        where = good[first]
        uv[pts] = cell[where] + d[where] + dx / 2
        xyz[pts] = mid[where]
        missing = np.isnan(uv[ids, 0])
        if not missing.any():
            break
        require(missing.sum() < limit, "Too many witness candidates")
        v, cell, d, ids = v[missing], cell[missing], d[missing], ids[missing]
        sub = children(v)
        lo, hi = frame(sub)
        q = targets[ids.repeat(4)]
        take = np.where(
            ((lo - half - GUARD <= q) & (q <= hi + half + GUARD)).all(axis=1)
        )[0]
        dx *= 0.5
        s = take // 4
        bits = np.array(((0, 0), (0, 1), (1, 0), (1, 1))) * dx
        v, ids, d, cell = sub[take], ids[s], d[s] + bits[take % 4], cell[s]
    require(
        np.isfinite(uv).all() and np.isfinite(xyz).all(),
        "Not every rounded point has a strict forward witness",
    )
    return uv, xyz


def displacement_bounds(before, after, ls, count):
    """Enclose ||post - pre|| in model units at the *same* parameters.

    The displacement vector itself is bilinear on each square. A component
    box contains it. The convex norm cannot exceed its largest corner value.
    """
    index = ls.owner
    changes = quad(after, *ls.cell.T) - quad(before, *ls.cell.T)
    invariant = (changes == 0).all(axis=(1, 2))
    steps = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) * ls.width
    delta = bilinear(changes[:, None, :, :], ls.offsets[:, None, :] + steps[None, :, :])
    lo, hi = frame(delta)
    nearest = np.maximum(0, np.maximum(lo, -hi))
    minnorm = np.maximum(0, np.linalg.norm(nearest, axis=1) - GUARD)
    maxnorm = np.linalg.norm(delta, axis=2).max(axis=1)
    # Exact equality across all four corners represents an invariant patch.
    maxnorm = np.where(invariant, 0, maxnorm + GUARD)
    a, b = group_bounds(index, minnorm[:, None], maxnorm[:, None], count)
    return a.ravel(), b.ravel()
