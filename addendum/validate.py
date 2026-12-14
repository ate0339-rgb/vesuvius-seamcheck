"""Quantitative checks for the June w038-045 repair. Original inputs stay read-only."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from seamcheck.grid import (
    check_mesh,
    expand_mask,
    isolated,
    repair,
    sample4,
    transfer4,
    valid,
)
from seamcheck.study import FLAT, HIGH, JULY, NORM, PARIS, pair


def require(x, message):
    if not x:
        raise ValueError(message)


def lengths(arr):
    return np.linalg.norm(arr.astype(np.float64, copy=False), axis=-1)


def summary(x):
    a = np.ravel(x)
    require(a.size and np.isfinite(a).all(), "Empty or nonfinite statistics")
    return dict(
        n=len(a),
        **{
            k: float(z)
            for k, z in zip(
                ("min", "p05", "median", "p95", "p99", "max"),
                np.quantile(a, [0, 0.05, 0.5, 0.95, 0.99, 1]),
                strict=True,
            )
        },
    )


def interior8(v):
    """Exact 8-wide invalid runs in one row with both outer anchors present."""
    invalid = np.pad(~v, ((0, 0), (1, 1))).astype("i1")
    edges = np.diff(invalid, axis=1)
    y, x = np.nonzero(edges == 1)
    ye, stop = np.nonzero(edges == -1)
    require(np.array_equal(y, ye), "Unpaired gaps")
    ok = (x > 0) & (stop < v.shape[1]) & ((stop - x) == 8)
    return y[ok], x[ok]


def run_counts(y, x, shape):
    counts = np.bincount(x, minlength=shape[1])
    return {
        "runs": len(y),
        "positions": int((counts > 0).sum()),
        "recurring": int((counts >= np.ceil(shape[0] / 10)).sum()),
        "largest_row_count": int(counts.max(initial=0)),
    }


def run_spacing(raw, repaired, mask, *, detail=None):
    """Do not skip partial repairs in the whole-grid audit."""
    v = valid(raw)
    y, x = interior8(v)
    keep = mask[y[:, None], x[:, None] + np.arange(8)].all(1)
    before = run_counts(y, x, v.shape)
    ya, xa = interior8(valid(repaired))
    after = run_counts(ya, xa, v.shape)
    before_key = y * v.shape[1] + x
    after_key = ya * v.shape[1] + xa
    unchanged = np.isin(after_key, before_key)
    after["same_start_and_width"] = int(unchanged.sum())
    after["newly_eight_wide"] = int((~unchanged).sum())
    after["repeated_horizontal_bands"] = run_counts(
        *interior8(valid(repaired).T), v.T.shape
    )["recurring"]
    ys, xs = y[keep], x[keep]
    idx = xs[:, None] + np.arange(-1, 9)
    points = repaired[ys[:, None], idx].astype(float)
    edges = lengths(np.diff(points, axis=1))
    chord = lengths(points[:, 9] - points[:, 0]) / 9
    # Compare nine new steps with four consecutive *measured* steps on each side.
    flank = np.r_[np.arange(-5, 0), np.arange(8, 13)]
    x0 = xs[:, None] + flank
    ok = (x0.min(1) >= 0) & (x0.max(1) < v.shape[1])
    x0 = x0.clip(0, v.shape[1] - 1)
    ok &= v[ys[:, None], x0].all(1)
    context = raw[ys[ok, None], x0[ok]].astype(float).reshape(-1, 2, 5, 3)
    base = np.median(lengths(np.diff(context, axis=2)).reshape(-1, 8), axis=1)
    require((base > 0).all(), "Zero median flank step")
    ratio = edges[ok].mean(1) / base
    # Retain every run locally, including those with incomplete flank support.
    if detail is not None:
        local = np.full((len(xs), 2), np.nan)
        local[ok, 0], local[ok, 1] = base, ratio
        detail.update(
            row=ys,
            start=xs,
            mean_step=edges.mean(1),
            chord_step=chord,
            flank_step=local[:, 0],
            path_ratio=local[:, 1],
        )
    # Ten percent is a reporting threshold, never a deletion rule.
    outside = (ratio < 0.90) | (ratio > 1.10)
    flags = [
        {"row": int(yr), "start": int(xr), "path_ratio": float(rv)}
        for yr, xr, rv in zip(
            ys[ok][outside], xs[ok][outside], ratio[outside], strict=True
        )
    ]
    per = []
    for start in np.unique(xs):
        here = xs[ok] == start
        if not here.any():
            continue
        per.append(
            dict(
                start=int(start), runs=int((xs == start).sum()), **summary(ratio[here])
            )
        )
    return {
        "before": before,
        "after": after,
        "complete_runs": int(keep.sum()),
        "full_run_points": int(8 * keep.sum()),
        "other_repaired_points": int(mask.sum() - 8 * keep.sum()),
        "complete_runs_without_full_context": int((~ok).sum()),
        "flanks": summary(base),
        "chord_step": summary(chord),
        "edge_steps": summary(edges),
        "path_ratio": summary(ratio),
        "outside_ten_percent": len(flags),
        "flagged": flags,
        "chord_ratio": summary(chord[ok] / base),
        "edge_ratio": summary(edges[ok] / base[:, None]),
        "by_start": per,
    }


def masked_replay(norm, flat, columns, offset):
    """Hide each supported cell with two valid neighbors in selected columns.

    Match only full eight-wide strips with intact original endpoints.
    Neither high-resolution interior targets nor scores feed back into recovery.
    """
    ids = np.asarray(columns, dtype=int) + offset
    require(
        np.all(np.diff(ids) > 3) and min(ids) > 1 and max(ids) < norm.shape[1] - 2,
        "Unusable controls",
    )
    require(
        np.min(np.abs(ids[:, None] - np.asarray(columns)[None, :])) >= 3,
        "A control touches an actual gap",
    )
    vn = valid(norm)
    # A natural isolated hole in a new test column could trigger the fail-closed
    # source check for that whole column. Do not widen the set of genuine repairs.
    reject = isolated(vn)[:, ids].any(axis=0)
    excluded = ids[reject].tolist()
    ids = ids[~reject]
    require(ids.size > 0, "No clean columns")
    hidden = np.zeros_like(vn)
    hidden[:, ids] = vn[:, ids - 1] & vn[:, ids] & vn[:, ids + 1]
    masked = norm.copy()
    masked[hidden] = -1
    predicted, edit, rule = repair(masked, flat)
    require(
        rule["verified_vertices"] == int(vn.sum() - hidden.sum()),
        "Hidden values used during alignment",
    )
    # Restore only synthetic holes for the prediction. Existing breaks stay as released.
    selected = hidden & edit
    masked[selected] = predicted[selected]
    return ids, excluded, hidden, masked, selected, rule


def hidden_trial(norm, flat, raw, columns, offset):
    """Score strips with untouched endpoints. Audit the remaining positions separately."""
    ids, excluded, hidden, masked, selected, rule = masked_replay(
        norm, flat, columns, offset
    )
    vn = valid(norm)
    target = valid(raw)
    lost = target & ~expand_mask(vn & ~hidden)
    eligible = lost & expand_mask(valid(masked))
    require(
        np.array_equal(lost, eligible), "Incomplete restoration of withheld positions"
    )
    start = 4 * ids - 2
    dy, dx = np.nonzero(eligible[:, start])
    xx = start[dx, None] + np.arange(-1, 9)
    good = target[dy[:, None], xx].all(1) & eligible[dy[:, None], xx[:, 1:-1]].all(1)
    good &= ~lost[dy, xx[:, 0]] & ~lost[dy, xx[:, -1]]
    dy, dx = dy[good], dx[good]
    require(dy.size > 0, "No intact held-out runs")
    xx = xx[good]
    xx8 = xx[:, 1:-1]
    yy8 = np.broadcast_to(dy[:, None], xx8.shape)
    test = sample4(masked, yy8, xx8).astype(np.float32).astype(float)
    left = raw[dy, xx[:, 0]].astype(float)
    right = raw[dy, xx[:, -1]].astype(float)
    bridge = left[:, None] + (right - left)[:, None] * (np.arange(1, 9)[:, None] / 9)
    actual = raw[yy8, xx8].astype(float)
    src = lengths(test - actual)
    line = lengths(bridge.astype(np.float32).astype(float) - actual)
    partial = eligible.copy()
    partial[yy8, xx8] = False
    rr, cc = np.where(partial)
    unpaired = None
    if rr.size:
        pred = sample4(masked, rr, cc).astype(np.float32).astype(float)
        unpaired = summary(lengths(pred - raw[rr, cc]))
    require(int(eligible.sum()) == src.size + rr.size, "Overlapping holdouts")
    by = []
    for i, c in enumerate(ids):
        m = dx == i
        if not m.any():
            continue
        by.append(
            {
                "column": int(c),
                "runs": int(m.sum()),
                "source_p95": float(np.quantile(src[m], 0.95)),
                "chord_p95": float(np.quantile(line[m], 0.95)),
            }
        )
    return {
        "offset": offset,
        "rejected_columns": excluded,
        "mask_points": int(hidden.sum()),
        "restored": int(selected.sum()),
        "index_rule": rule["source_rc"],
        "align_vertices": rule["verified_vertices"],
        "withheld_native": int(lost.sum()),
        "recovered_native": int(eligible.sum()),
        "tested_runs": len(dy),
        "tested_points": int(src.size),
        "outside_paired_test": int(lost.sum() - src.size),
        "source_unpaired": unpaired,
        "source": summary(src),
        "chord": summary(line),
        "runs_better_mean": int((src.mean(1) < line.mean(1)).sum()),
        "runs_equal_mean": int((src.mean(1) == line.mean(1)).sum()),
        "columns_better_p95": sum(a["source_p95"] < a["chord_p95"] for a in by),
        "by_position": [
            {
                "position": i + 1,
                "source": summary(src[:, i]),
                "chord": summary(line[:, i]),
            }
            for i in range(8)
        ],
        "by_column": by,
    }


def geometry(cache, *, detail=None):
    refs = {}
    norm = pair(cache, PARIS + NORM, refs)
    flat = pair(cache, PARIS + FLAT, refs)
    raw = pair(cache, HIGH, refs)
    fixed, _, info = repair(norm, flat)
    high, edit, native = transfer4(norm, fixed, raw)
    require(
        native["retained_unchanged"] and native["restored"] == int(edit.sum()),
        "Unexpected writes",
    )
    metrics = {
        "june": native,
        "spacing": run_spacing(raw, high, edit, detail=detail),
        "holdouts": [
            hidden_trial(norm, flat, raw, info["columns"], d) for d in (-5, 5)
        ],
    }
    return metrics, raw, high, edit, refs


def closest(exe, surface, queries, reverse=False):
    """Pass the public geometry to a local helper without persisting it in reports."""
    import tempfile

    check_mesh(surface)
    require(
        queries.ndim == 2 and queries.shape[1] == 3 and valid(queries).all(),
        "Invalid queries",
    )
    n = len(queries)
    require(0 < n <= 6_000_000, "Expected 1 to 6,000,000 query points")
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as dst:
        np.array([*surface.shape[:2], n, int(reverse)], dtype="=u8").tofile(src)
        np.ascontiguousarray(surface, dtype="=f4").tofile(src)
        np.ascontiguousarray(queries, dtype="=f4").tofile(src)
        src.seek(0)
        subprocess.run([str(exe.resolve())], stdin=src, stdout=dst, check=True)
        dst.seek(0)
        pairs = np.fromfile(dst, dtype="=f8")
    require(pairs.size == 2 * n and np.isfinite(pairs).all(), "Invalid result")
    d, ids = pairs.reshape(-1, 2).T
    require(
        np.all(
            (d >= 0)
            & (ids >= 0)
            & (ids < surface.shape[0] * surface.shape[1])
            & (ids == np.floor(ids))
        ),
        "Invalid distances",
    )
    ids = ids.astype(np.int64)
    r, c = np.divmod(ids, surface.shape[1])
    require(
        ((r < surface.shape[0] - 1) & (c < surface.shape[1] - 1)).all(),
        "Invalid cell index",
    )
    return d, ids


def paired_queries(raw, high, edit):
    v = valid(raw)
    runs, x = interior8(v)
    cc = x[:, None] + np.arange(8)
    ok = edit[runs[:, None], cc].all(1)
    rows = runs[ok]
    start = x[ok]
    left = raw[rows, start - 1].astype(float)
    right = raw[rows, start + 8].astype(float)
    mid = left[:, None, :] + (right - left)[:, None, :] * (np.arange(1, 9)[:, None] / 9)
    whole = np.flatnonzero(edit)
    locations = rows[:, None] * edit.shape[1] + cc[ok]
    mapping = np.searchsorted(whole, locations)
    require(np.array_equal(whole[mapping], locations), "Unexpected edit order")
    controls = np.concatenate([left, right, mid.reshape(-1, 3)]).astype(np.float32)
    query = np.concatenate([high[edit], controls])
    return query, mapping, rows, start


def complete(v):
    return v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]


def boundary_near(surface, ids):
    from scipy.ndimage import binary_erosion

    q = complete(valid(surface))
    near = ~binary_erosion(q, structure=np.ones((3, 3), dtype=bool), border_value=0)
    y, x = np.divmod(ids, surface.shape[1])
    require(q[y, x].all(), "Match on invalid face")
    return near[y, x], int(q.sum())


def compare(raw, high, edit, reference, exe, reverse, *, detail=None):
    queries, indices, rows, start = paired_queries(raw, high, edit)
    distances, ids = closest(exe, reference, queries, reverse=reverse)
    n = int(edit.sum())
    m = len(rows)
    repaired, left, right, baseline = np.split(distances, [n, n + m, n + 2 * m])
    chord = baseline.reshape(m, 8)
    source = repaired[indices]
    near, bound_quads = boundary_near(reference, ids[:n])
    flanks = np.stack([left, right], axis=1)
    if detail is not None:
        require(
            np.array_equal(rows, detail["row"])
            and np.array_equal(start, detail["start"]),
            "Per-run comparison does not align with spacing data",
        )
        detail.update(
            source_mean=source.mean(1),
            source_max=source.max(1),
            chord_mean=chord.mean(1),
            left_distance=left,
            right_distance=right,
        )
    worst = int(np.argmax(repaired))
    y, x = np.unravel_index(np.flatnonzero(edit)[worst], edit.shape)
    by = []
    for c in np.unique(start):
        k = start == c
        by.append(
            {
                "start": int(c),
                "runs": int(k.sum()),
                "source_p95": float(np.quantile(source[k], 0.95)),
                "chord_p95": float(np.quantile(chord[k], 0.95)),
                "flanks_p95": float(np.quantile(flanks[k], 0.95)),
            }
        )
    in_strip = np.flatnonzero((rows == y) & (start <= x) & (x < start + 8))
    anchors = None
    if in_strip.size:
        require(in_strip.size == 1, "Ambiguous anchor pair")
        i = int(in_strip[0])
        anchors = {
            "start": int(start[i]),
            "left": float(left[i]),
            "right": float(right[i]),
        }
    result = {
        "worst_run_anchors": anchors,
        "reference_quads": bound_quads,
        "all_repaired": summary(repaired),
        "worst_june_rc": [int(y), int(x)],
        "nearest_quad_near_boundary": int(near.sum()),
        "paired_runs": m,
        "untouched_endpoints": summary(flanks),
        "source_in_runs": summary(source),
        "chord_in_runs": summary(chord),
        "paired_difference_of_means": summary(source.mean(1) - chord.mean(1)),
        "runs_source_closer": int((source.mean(1) < chord.mean(1)).sum()),
        "runs_equal": int((source.mean(1) == chord.mean(1)).sum()),
        "by_start": by,
    }
    # Exclude one native stripe at a time. This measures sensitivity to a
    # single stripe, not statistical uncertainty about other scrolls.
    closer = source.mean(1) < chord.mean(1)
    starts = np.unique(start)
    rates = [float(closer[start != c].mean()) for c in starts if np.any(start != c)]
    if rates:
        result["closer_leave_one_start_out"] = [min(rates), max(rates)]
    # This comparison is directional. Layer identity need not be shared.
    result["runs_peak_above_40"] = int((source.max(1) > 40).sum())
    result["runs_peak_above_40_both_endpoints_within_10"] = int(
        ((source.max(1) > 40) & (flanks.max(1) <= 10)).sum()
    )
    result["distance_bins"] = {
        str(c): int((repaired > c).sum()) for c in [1, 2, 5, 10, 20, 40]
    }
    yr, xr = np.nonzero(edit)
    flagged = []
    for k in np.flatnonzero(repaired > 40):
        flagged.append(
            {"row": int(yr[k]), "column": int(xr[k]), "distance": float(repaired[k])}
        )
    return result, repaired, flagged


def write_csv(file, rows, fields):
    with file.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_details(path, arrays):
    """The optional data products with individual indices stay on the local machine."""
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(arrays)
        for values in zip(*arrays.values(), strict=True):
            w.writerow(["" if np.isnan(x) else x for x in values])


def run(cache, out, exe):
    require(not out.exists(), "Use a fresh output directory")
    require(exe.is_file(), "Compile the C++ helper and pass its path with --exe")
    detail = {}
    metrics, raw, high, edit, refs = geometry(cache, detail=detail)
    print("Transfer and both holdouts complete", flush=True)
    jul = pair(cache, JULY, refs)
    a, da, flagged = compare(raw, high, edit, jul, exe, False, detail=detail)
    print("July reference, NW to SE diagonal complete", flush=True)
    b, db, _ = compare(raw, high, edit, jul, exe, True)
    print("July reference, NE to SW diagonal complete", flush=True)
    metrics.update(
        input_sha256=refs,
        july_main=a,
        july_other=b,
        diagonal_sensitivity=summary(np.abs(da - db)),
    )
    out.mkdir(parents=True, exist_ok=False)
    write_details(out / "runs.csv", detail)
    write_csv(out / "large-distance.csv", flagged, ["row", "column", "distance"])
    write_csv(
        out / "unusual-spacing.csv",
        metrics["spacing"].pop("flagged"),
        ["row", "start", "path_ratio"],
    )
    (out / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.out, args.exe)
