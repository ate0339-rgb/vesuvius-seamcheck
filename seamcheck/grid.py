"""Conservative recovery of normalized tifxyz scan grids from their flattened parent."""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile

# Distances are Euclidean and measured in the coordinate frame of each input.
TOLERANCE = 0.05


class Mismatch(ValueError):
    """The pair fails an identity check. No repair should be written."""


def load_grid(path):
    a = [tifffile.imread(Path(path) / (c + ".tif")) for c in "xyz"]
    if any(v.ndim != 2 or v.dtype != np.float32 or v.shape != a[0].shape for v in a):
        raise Mismatch("Expected three single-plane float32 TIFFs with the same shape.")
    return np.stack(a, axis=-1)


def check_mesh(a):
    if a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 2 or a.dtype != np.float32:
        raise Mismatch("Expected H x W x 3 float32, both dimensions at least 2.")
    for k in range(0, len(a), 128):
        v = a[k : k + 128]
        if not np.isfinite(v).all():
            raise Mismatch("Non-finite geometry.")
        sentinel = (v == -1).sum(axis=-1)
        if np.any((sentinel != 0) & (sentinel != 3)):
            raise Mismatch("Ambiguous partial sentinel. Resolve it before repair.")


def valid(a):
    return np.isfinite(a).all(axis=-1) & (a != -1).all(axis=-1)


def isolated(mask):
    """Only inner one-cell-wide gaps with observed cells on both sides."""
    gaps = np.zeros_like(mask)
    gaps[:, 1:-1] = mask[:, :-2] & ~mask[:, 1:-1] & mask[:, 2:]
    return gaps


def select(mask):
    """Find recurring vertical gaps. Pass mask.T to screen rows."""
    gaps = isolated(mask)
    support = gaps.sum(axis=0)
    columns = np.flatnonzero(support >= max(10, math.ceil(len(mask) / 10)))
    chosen = np.zeros_like(mask)
    chosen[:, columns] = gaps[:, columns]
    return chosen, columns


def metrics(x):
    if len(x) == 0:
        raise Mismatch("Empty comparison set.")
    return dict(
        zip(
            ("median", "p95", "p99", "max"),
            np.quantile(x, [0.5, 0.95, 0.99, 1]).round(8).tolist(),
        )
    )


def _anchors(norm, flat, vn, vf):
    # Match a deterministic set of known vertices. Index one axis, check the
    # other two explicitly. No closest-point filling of missing coordinates.
    rr, cc = np.where(vn)
    if len(rr) < 128:
        raise Mismatch("Not enough measured vertices.")
    take = np.linspace(0, len(rr) - 1, min(len(rr), 384), dtype=np.int64)
    rows, cols = rr[take], cc[take]
    anchors = norm[rows, cols]
    dim = int(np.ptp(anchors, axis=0).argmax())
    src_ids = np.flatnonzero(vf)
    src = flat.reshape(-1, 3)
    ordered = src_ids[np.argsort(src[src_ids, dim])]
    xs = src[ordered, dim].astype(np.float64)
    pairs = []
    for r, c, xyz in zip(rows, cols, anchors, strict=True):
        lo, hi = np.searchsorted(xs, [float(xyz[dim]) - 0.051, float(xyz[dim]) + 0.051])
        candidates = ordered[lo:hi]
        delta = np.linalg.norm(src[candidates].astype(float) - xyz, axis=1)
        good = candidates[delta <= TOLERANCE]
        if len(good) == 1:
            y, x = divmod(int(good[0]), flat.shape[1])
            pairs.append((int(r), int(c), y, x))
    if len(pairs) < 0.90 * len(rows):
        raise Mismatch("Too few unique coordinate matches. Check the source and scan.")
    return pairs


def align(norm, flat):
    """Infer flips + integer crop. Require agreement on EVERY previously valid point."""
    check_mesh(norm)
    check_mesh(flat)
    vn, vf = valid(norm), valid(flat)
    pairs = _anchors(norm, flat, vn, vf)
    votes = Counter(
        (sy, sx, y - sy * r, x - sx * c)
        for r, c, y, x in pairs
        for sy in [1, -1]
        for sx in [1, -1]
    )
    top = votes.most_common(2)
    (sy, sx, by, bx), score = top[0]
    if score < 0.98 * len(pairs) or score == top[1][1]:
        raise Mismatch("No unambiguous integer crop and flip.")
    h, w = vn.shape
    rows, cols = by + sy * np.arange(h), bx + sx * np.arange(w)
    if (
        min(rows.min(), cols.min()) < 0
        or rows.max() >= len(flat)
        or cols.max() >= flat.shape[1]
    ):
        raise Mismatch("Mapped grid extends beyond source.")
    src = flat[rows[:, None], cols[None, :]]
    support = vf[rows[:, None], cols[None, :]]
    if np.any(vn & ~support):
        raise Mismatch("Target has measured vertices absent from mapped source.")
    err = np.linalg.norm(norm[vn].astype(float) - src[vn], axis=1)
    if err.max() > TOLERANCE:
        raise Mismatch(
            f"Known-coordinate error {float(err.max()):.6f} exceeds {TOLERANCE}."
        )
    return src, {
        "source_rc": [[sy, by], [sx, bx]],
        "agreeing_anchors": score,
        "unique_anchors": len(pairs),
        "verified_vertices": len(err),
        "known_error": metrics(err),
        "source_only": int((support & ~vn).sum()),
    }


def repair(norm, flat):
    """Return an independent repaired grid, an edit mask and an audit dictionary."""
    source, audit = align(norm, flat)
    vn = valid(norm)
    changed, columns = select(vn)
    if len(columns) < 3:
        raise Mismatch("Fewer than three recurring columns. No edit.")
    if not np.all(norm[changed] == -1):
        raise Mismatch("Partial sentinel or non-finite entry at a candidate.")
    if not valid(source[changed]).all():
        raise Mismatch("Missing source vertex. No gap interpolation allowed.")
    y, x = np.where(changed)
    midpoint = (norm[y, x - 1].astype(float) + norm[y, x + 1]) * 0.5
    delta = np.linalg.norm(midpoint - source[changed], axis=1)
    out = norm.copy()
    out[changed] = source[changed]
    audit.update(
        columns=columns.tolist(),
        restored=int(changed.sum()),
        positions_left_outside_rule=audit["source_only"] - int(changed.sum()),
        midpoint_distance_to_source=metrics(delta),
        retained_unchanged=bool(
            np.array_equal(out[~changed].view("uint32"), norm[~changed].view("uint32"))
        ),
    )
    return out, changed, audit


def holdout(norm, flat, columns, *, return_controls=False):
    """Hide adjacent intact stripes, recompute alignment blind, and compare on known XYZ."""
    vn = valid(norm)
    # An adjacent stripe cannot use the actually missing column as its left edge.
    # Use a separate control offset at +3, excluding the real gaps.
    candidates = np.asarray(columns) + 3
    candidates = candidates[(candidates > 0) & (candidates < vn.shape[1] - 1)]
    # A column already containing isolated holes could make the strict whole-
    # column safeguard reject the experiment. Test intact columns only.
    candidates = candidates[~isolated(vn)[:, candidates].any(axis=0)]
    selected = np.zeros_like(vn)
    selected[:, candidates] = (
        vn[:, candidates - 1] & vn[:, candidates] & vn[:, candidates + 1]
    )
    if not selected.any():
        raise Mismatch("No test support.")
    masked = norm.copy()
    masked[selected] = -1
    result, edited, _ = repair(masked, flat)
    test = edited & selected
    y, x = np.where(test)
    predicted = result[test].astype(float)
    truth = norm[test].astype(float)
    base = (norm[y, x - 1].astype(float) + norm[y, x + 1]) * 0.5
    stats = {
        "tested_columns": len(candidates),
        "hidden": int(selected.sum()),
        "recovered": len(y),
        "source_copy_error": metrics(np.linalg.norm(predicted - truth, axis=1)),
        "linear_midpoint_error": metrics(np.linalg.norm(base - truth, axis=1)),
    }

    if return_controls:
        return stats, ((y, x), predicted)
    return stats


def expand_mask(v, factor=4):
    """Exact support of an even-factor, pixel-centered bilinear transfer."""
    if factor < 2 or factor % 2:
        raise ValueError("Only even integer factors >=2 supported")
    f = np.pad(v, 1, mode="edge")
    m = f[:-1, :-1] & f[:-1, 1:] & f[1:, :-1] & f[1:, 1:]
    k = factor // 2
    return m.repeat(factor, 0).repeat(factor, 1)[k:-k, k:-k]


def sample4(mesh, r, c):
    """Pixel-center mapping, clamped at edges. XYZ also scales by exactly four."""
    y = np.clip((r + 0.5) / 4 - 0.5, 0, mesh.shape[0] - 1)
    x = np.clip((c + 0.5) / 4 - 0.5, 0, mesh.shape[1] - 1)
    iy = np.minimum(y.astype(np.int64), mesh.shape[0] - 2)
    ix = np.minimum(x.astype(np.int64), mesh.shape[1] - 2)
    dy, dx = (y - iy)[..., None], (x - ix)[..., None]
    top = mesh[iy, ix] * (1 - dx) + mesh[iy, ix + 1] * dx
    bottom = mesh[iy + 1, ix] * (1 - dx) + mesh[iy + 1, ix + 1] * dx
    return 4 * ((1 - dy) * top + dy * bottom)


def transfer4(norm, fixed, release):
    """Only for a released mesh verified to be the native aligned 4x export."""
    for grid in (norm, fixed, release):
        check_mesh(grid)
    if norm.shape != fixed.shape or not np.array_equal(
        norm[valid(norm)], fixed[valid(norm)]
    ):
        raise Mismatch("Previously supported locations must not move.")
    before, after = expand_mask(valid(norm)), expand_mask(valid(fixed))
    if not np.array_equal(before, valid(release)):
        raise Mismatch("Published 4x mask differs. Refusing transfer.")
    gain = after & ~before
    if not np.all(release[gain] == -1):
        raise Mismatch("Non-sentinel data at proposed fill sites.")
    worst = 0.0
    for i in range(0, len(release), 64):
        r, c = np.where(before[i : i + 64])
        r += i
        pred = sample4(norm, r, c)
        err = np.linalg.norm(pred - release[r, c], axis=1)
        if not np.isfinite(err).all():
            raise Mismatch("Non-finite interpolation error.")
        worst = max(worst, float(err.max(initial=0)))
        if worst > TOLERANCE:
            raise Mismatch("4x geometry check failed. Different transform or mesh.")
    out = release.copy()
    r, c = np.where(gain)
    out[r, c] = sample4(fixed, r, c)
    if not np.array_equal(valid(out), after):
        raise Mismatch("Unexpected post-transfer support.")
    return (
        out,
        gain,
        {
            "verified_vertices": int(before.sum()),
            "max_error": worst,
            "mask_mismatches": 0,
            "restored": int(gain.sum()),
            "after": int(after.sum()),
            "retained_unchanged": all(
                np.array_equal(
                    out[i : i + 64][~gain[i : i + 64]].view("uint32"),
                    release[i : i + 64][~gain[i : i + 64]].view("uint32"),
                )
                for i in range(0, len(out), 64)
            ),
        },
    )
