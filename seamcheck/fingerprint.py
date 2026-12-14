"""Diagnose old normalized tifxyz masks without altering a single vertex.

Read the repository's fingerprint note for interpretation. This models a
specific UV lattice, triangle order and binary32 arithmetic. It does not
identify a compiler, build, exporter version or the intention behind a mask.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .grid import Mismatch, align, load_grid, select, valid
from .study import pair

# 0=NW, 1=NE, 2=SW, 3=SE after registration. Signs map output to source.
# The ordered triangles affect floating-point edge tests, even in one square.
FACES = {
    (-1, -1): ((1, 3, 2), (1, 2, 0)),
    (1, 1): ((2, 0, 1), (2, 1, 3)),
    (-1, 1): ((0, 2, 3), (0, 3, 1)),
    (1, -1): ((3, 1, 0), (3, 0, 2)),
}
ROOT = Path(__file__).resolve().parents[1]
F32 = np.float32


def _bins(n):
    """Local edge coordinates from an integer lattice with a float UV round trip."""
    if not 2 <= n <= 2**20:
        raise ValueError("Expected a dimension between 2 and 2^20")
    axis = np.arange(n, dtype=np.float32)
    scale = F32(n - 1)
    offset = (axis / scale) * scale - axis
    intervals = np.column_stack((offset[:-1], F32(1.0) + offset[1:]))
    pairs, codes = np.unique(intervals, axis=0, return_inverse=True)
    return pairs, codes.reshape(-1)


def _contract(a, b, c, e):
    """Evaluate a*b - round32(c*e), with just one rounding on the leading product.

    On this bounded lattice the unrounded leading binary32 product fits exactly
    in 53 bits. TwoSum recovers the low part of the subsequent subtraction.
    Only a binary64 result exactly on a binary32 midpoint can double-round.
    If its low part was nonzero, move it off the midpoint in that direction.
    """
    x = np.asarray(a, dtype=np.float64) * b
    y = -np.asarray(c * e, dtype=np.float64)
    s = x + y
    tmp = s - x
    err = (x - (s - tmp)) + (y - tmp)
    r = np.asarray(s, dtype=np.float32)
    if not np.any(err):
        return r
    other = np.nextafter(r, np.where(s > r, F32(np.inf), F32(-np.inf)))
    mid = (r.astype(np.float64) + other.astype(np.float64)) * 0.5
    adjust = (s == mid) & (((err > 0) & (s > r)) | ((err < 0) & (s < r)))
    return np.where(adjust, other, r)


def _weights(points, xy, fused):
    """Product differences either contract the leading product or round both."""
    origin, second, third = points
    u, v, d = third - origin, second - origin, xy - origin

    def dot(a, b):
        return (a * b).sum(axis=-1)

    def minor(a, b, c, e):
        if fused:
            return _contract(a, b, c, e)
        return a * b - c * e

    uu, uv, vv = dot(u, u), dot(u, v), dot(v, v)
    du, dv = dot(u, d), dot(v, d)
    determinant = minor(uu, vv, uv, uv)
    if np.any(determinant <= 0):
        raise Mismatch("Degenerate grid triangle")
    reciprocal = F32(1) / determinant
    a = minor(vv, du, uv, dv) * reciprocal
    b = minor(uu, dv, uv, du) * reciprocal
    return np.stack((F32(1) - a - b, b, a))


def _lookup(shape, signs=(-1, -1), fused=True):
    """Group equal local intervals and test each corner in each state once."""
    h, w = shape
    x, cols = _bins(w)
    y, rows = _bins(h)
    corners = np.stack(
        [
            np.stack(np.meshgrid(x[:, col], y[:, row]), axis=-1)
            for row in (0, 1)
            for col in (0, 1)
        ]
    )
    hits = np.zeros((4, len(y), len(x)), bool)
    for k in range(4):
        sample = np.array([k % 2, k // 2], dtype=np.float32)
        for face in FACES[signs]:
            weights = _weights(corners[list(face)], sample, fused)
            hits[k] |= (weights >= 0).all(axis=0)
    return hits, rows, cols


def shape_risk(shape, signs=(-1, -1)):
    """Interior holes under full support, solely from shape and orientation."""
    hits, rows, cols = _lookup(shape, signs)

    # States of the two adjacent intervals on each side of each interior vertex.
    def adjacent(index):
        paired = np.stack((index[:-1], index[1:]), axis=1)
        pairs, counts = np.unique(paired, axis=0, return_counts=True)
        return pairs, counts

    y, nr = adjacent(rows)
    x, nc = adjacent(cols)
    covered = np.zeros((len(y), len(x)), bool)
    for k in range(4):
        iy = y[:, 1 - k // 2]
        ix = x[:, 1 - k % 2]
        covered |= hits[k][np.ix_(iy, ix)]
    return int(np.sum((~covered) * nr[:, None] * nc[None, :]))


def _quads(mask):
    return mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]


def replay(parent, signs=(-1, -1), fused=True):
    """Predict support from an aligned parent validity mask only."""
    if parent.ndim != 2 or parent.dtype != np.bool_:
        raise ValueError("Expected a two-dimensional boolean mask")
    hits, rows, cols = _lookup(parent.shape, signs, fused)
    quads = _quads(parent)
    target = np.zeros_like(parent)
    for k in range(4):
        region = target[k // 2 : k // 2 + len(rows), k % 2 : k % 2 + len(cols)]
        region |= quads & hits[k][np.ix_(rows, cols)]
    return target


def _strict_interior(mask):
    # Four valid quads meet at a vertex exactly when its entire 3x3 is valid.
    inner = np.zeros_like(mask)
    inner[1:-1, 1:-1] = _quads(_quads(mask))
    return inner


def inspect(normalized, flattened):
    """Score both numerical hypotheses and two geometric references."""
    source, audit = align(normalized, flattened)
    signs = tuple(m[0] for m in audit["source_rc"])
    original = valid(source)
    seen = valid(normalized)
    inner = _strict_interior(original)
    q = _quads(original)
    # Half-open reference in *output* coordinates, lower-left corner per quad.
    single = np.pad(q, ((1, 0), (0, 1)))
    closed = np.zeros_like(original)
    for r in range(2):
        for c in range(2):
            closed[r : r + q.shape[0], c : c + q.shape[1]] |= q
    fused = replay(original, signs, True)
    split = replay(original, signs, False)
    modes = {
        "contract_first_product": fused,
        "separate_products": split,
        "any_incident_quad": closed,
        "one_corner_per_quad": single,
        "upper_left_only": np.pad(q, ((0, 1), (0, 1))),
        "upper_right_only": np.pad(q, ((0, 1), (1, 0))),
        "lower_right_only": np.pad(q, ((1, 0), (1, 0))),
    }
    errors = {name: int((pred != seen).sum()) for name, pred in modes.items()}
    exact = [name for name, e in errors.items() if e == 0]
    candidates, columns = select(seen)
    lost = inner & ~seen
    supported = candidates & original
    return {
        "shape": list(seen.shape),
        "source_rc": audit["source_rc"],
        "max_known_coordinate_error": audit["known_error"]["max"],
        "tested_locations": int(seen.size),
        "mismatched_mask_bits": errors,
        "exact_matches": exact,
        "missing_in_strict_interior": int(lost.sum()),
        "strict_interior_missed_by_seamcheck": int((lost & ~candidates).sum()),
        "source_supported_stripe_candidates": int(supported.sum()),
        "stripe_columns": len(columns),
        "unavailable_source_candidates": int((candidates & ~original).sum()),
        "source_only": int((original & ~seen).sum()),
    }


def all_orders(shape):
    return {
        "unflipped": shape_risk(shape, (1, 1)),
        "both_axes_flipped": shape_risk(shape, (-1, -1)),
        "rows_flipped": shape_risk(shape, (-1, 1)),
        "columns_flipped": shape_risk(shape, (1, -1)),
    }


def screen(catalog):
    """Screen the four axis-flip orders. No actual mask is an input."""
    for row in catalog:
        shape = (int(row["height"]), int(row["width"]))
        risks = all_orders(shape)
        if any(risks.values()):
            yield row, risks


def run_catalog(cache):
    with (ROOT / "results/catalog.csv").open(encoding="utf-8-sig") as f:
        catalog = list(csv.DictReader(f))
    cases = []
    manifest = {}
    for row, risk in screen(catalog):
        path = row["normalized_prefix"]
        if not path.endswith("/tifxyz_normalized/"):
            raise Mismatch("Unexpected dataset layout")
        parent = path.removesuffix("tifxyz_normalized/") + "tifxyz_flattened/"
        n = pair(cache, path, manifest)
        if n.shape[:2] != (int(row["height"]), int(row["width"])):
            raise Mismatch("Normalized shape differs from catalog")
        if any(manifest[path + c + ".tif"] != row[c + "_sha256"] for c in "xyz"):
            raise Mismatch("Normalized file differs from catalog")
        flat = pair(cache, parent, manifest)
        cases.append(
            {"normalized_prefix": path, "full_grid_risk": risk, **inspect(n, flat)}
        )
    return {
        "screened": len(catalog),
        "flagged": len(cases),
        "cases": cases,
        "input_sha256": manifest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    local = commands.add_parser("pair", help="Read two local tifxyz directories")
    local.add_argument("normalized", type=Path)
    local.add_argument("flattened", type=Path)
    catalog = commands.add_parser(
        "catalog", help="Download or reuse the seven flagged pairs"
    )
    catalog.add_argument("--cache", type=Path, required=True)
    catalog.add_argument("--out", type=Path, required=True)
    risk = commands.add_parser(
        "shape", help="Count mathematical risks on a complete rectangle"
    )
    risk.add_argument("height", type=int)
    risk.add_argument("width", type=int)
    args = parser.parse_args()
    if args.action == "pair":
        result = inspect(load_grid(args.normalized), load_grid(args.flattened))
    elif args.action == "shape":
        dims = (args.height, args.width)
        result = {"height_width": dims, **all_orders(dims)}
    else:
        if args.out.exists():
            parser.error("Choose a new report path")
        result = run_catalog(args.cache)
        with args.out.open("x", encoding="utf-8") as dest:
            json.dump(result, dest, indent=2, allow_nan=False, sort_keys=True)
            dest.write("\n")
        result = {"screened": result["screened"], "flagged": result["flagged"]}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
