"""Assess the repair on publicly released inkwind points, without executing third-party code."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import requests
from addendum.check import REFERENCE
from addendum.validate import require, summary
from seamcheck.grid import repair, transfer4, valid
from seamcheck.study import FLAT, HIGH, NORM, PARIS, pair

from tracks.inverse import (
    GUARD,
    bilinear,
    displacement_bounds,
    frame,
    group_bounds,
    locate,
    quad,
    subcorners,
    witnesses,
)

UPSTREAM = "bbb1f7b3e472122c7cd6171d59899a1d93bf2a63"
SEGMENT = "20260623143441-w038-045"
FILES = {
    "constraints": (
        SEGMENT + "-inkwind-same_windings.json",
        "6ecc7f950ada41b34eef117c466df2a576140f64fd5d543dd73e723eafe06b53",
    ),
    "lines": (
        SEGMENT + "-inkwind-lines.json",
        "adde42062a94eda4c1a1e33d52c0bcdd3fce456c95e5bf6ffda46a6268ff53ee",
    ),
}
MICRONS = 2.4


def pinned(cache, which):
    name, sha = FILES[which]
    file = cache / name
    if file.is_file():
        buf = file.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/apoorvdarshan/inkwind/{UPSTREAM}/results/gen0623/{which}/{name}"
        with requests.get(url, timeout=(10, 35), stream=True) as r:
            r.raise_for_status()
            payload = bytearray()
            for part in r.iter_content(65536):
                payload.extend(part)
                require(len(payload) <= 500000, "Unexpected JSON size")
            buf = bytes(payload)
    require(hashlib.sha256(buf).hexdigest() == sha, "Unrecognized inkwind input")
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(buf)
    return json.loads(buf)


def population(cache):
    public = pinned(cache, "constraints")
    meta = pinned(cache, "lines")
    require(
        public["coordinates"] == {"volume_uuid": "20260411134726", "scale_factor": 0.25}
        and meta["segment"] == SEGMENT,
        "Unexpected frame",
    )
    groups = public["collections"]
    lines = meta["lines"]
    require(len(groups) == len(lines) == 97, "Unexpected population")
    targets = []
    spans = []
    for i, line in enumerate(lines, start=1):
        collection = groups[str(i)]
        require(
            collection["uuid"] == line["uuid"]
            and collection["name"] == line["name"]
            and collection["metadata"]["segment"] == SEGMENT,
            "Collection identity changed",
        )
        start = len(targets)
        for key in sorted(collection["points"], key=int):
            rec = collection["points"][key]
            targets.append(rec["p"])
        require(len(targets) - start == line["points"], "Line lengths differ")
        spans.append(slice(start, len(targets)))
    xyz = np.asarray(targets, dtype=float) * 4.0
    require(xyz.shape == (3024, 3) and np.isfinite(xyz).all(), "Unexpected data")
    return xyz, lines, spans


def prepare(cache):
    refs = {}
    norm, flat, raw = [
        pair(cache, name, refs) for name in [PARIS + NORM, PARIS + FLAT, HIGH]
    ]
    hashes = json.loads(REFERENCE.read_text())["input_sha256"]
    require(
        len(refs) == 9 and all(hashes[k] == sha for k, sha in refs.items()),
        "Unexpected mesh inputs",
    )
    fixed, _, meta = repair(norm, flat)
    high, edit, _ = transfer4(norm, fixed, raw)
    return raw, high, edit, meta["columns"]


def bridge(raw):
    """Independent array implementation of the inkwind row-gap criterion.

    The reference step uses initially valid horizontal edges every 25th row.
    Reject boundary runs and gaps above 10. The endpoint distance for a gap
    of g vertices must be within ten percent of (g+1) times the step.
    """
    rawgood = valid(raw)
    base = raw.astype(float)
    ref = base[::25]
    edge = rawgood[::25, 1:] & rawgood[::25, :-1]
    require(edge.any(), "No supported reference edges")
    typical = float(np.median(np.linalg.norm(np.diff(ref, axis=1)[edge], axis=1)))
    require(typical > 0, "Degenerate reference spacing")
    inside = np.pad(~rawgood, ((0, 0), (1, 1)), constant_values=False)
    starts = np.nonzero(inside[:, 1:] & ~inside[:, :-1])
    ends = np.nonzero(inside[:, :-1] & ~inside[:, 1:])
    require(np.array_equal(starts[0], ends[0]), "Unpaired run bounds")
    y, a = starts
    z = ends[1]
    ok = (a > 0) & (z < base.shape[1]) & (z - a <= 10)
    y, x, z = y[ok], a[ok] - 1, z[ok]
    span = z - x
    left, right = base[y, x], base[y, z]
    keep = np.abs(np.linalg.norm(right - left, axis=1) / (span * typical) - 1) <= 0.1
    touched = np.zeros_like(rawgood)
    for i in range(1, 11):
        w = keep & (span > i)
        base[y[w], x[w] + i] = left[w] + i / span[w, None] * (right[w] - left[w])
        touched[y[w], x[w] + i] = True
    require(not (touched & rawgood).any(), "Unexpected overwrite by chord")
    return base, touched, typical


def support(good, ls, n):
    r, c = ls.cell.T
    ok = good[r, c] & good[r + 1, c] & good[r, c + 1] & good[r + 1, c + 1]
    count = np.bincount(ls.owner, minlength=n)
    given = np.bincount(ls.owner[ok], minlength=n)
    require(np.all(count > 0), "Unmatched sample")
    require(np.all((given == count) | (given == 0)), "Ambiguous stencil support")
    return given == count


def project(grid, uv):
    ij = np.floor(uv).astype(int)
    return bilinear(quad(grid, *ij.T), uv - ij)


def line_stats(spans, lines, present):
    rows = []
    for line, s in zip(lines, spans, strict=True):
        keep = present[s]
        miss = np.flatnonzero(~keep)
        lengths = np.diff(np.r_[-1, miss, len(keep)]) - 1
        # Only a fixed sample replay. Do not infer a new detector output.
        parts = lengths[lengths >= 6]
        rows.append(
            {
                "name": line["name"],
                "samples": len(keep),
                "unsupported": len(miss),
                "internal": bool((~keep[1:-1]).any()),
                "parts_ge6": len(parts),
                "in_parts_ge6": int(parts.sum()),
                "listed_pairs": line["xray_pairs"],
                "listed_agree": line["xray_agree"],
            }
        )
    affected = [row for row in rows if row["unsupported"]]
    return {
        "collections": len(rows),
        "affected": len(affected),
        "internal": sum(row["internal"] for row in rows),
        "lost_samples": sum(row["unsupported"] for row in rows),
        "original_fixed_sample_parts_ge6": sum(row["parts_ge6"] for row in rows),
        "original_fixed_samples_in_parts_ge6": sum(row["in_parts_ge6"] for row in rows),
        "listed_pairs": sum(row["listed_pairs"] for row in rows),
        "listed_agree": sum(row["listed_agree"] for row in rows),
        "listed_pairs_on_affected_collections": sum(
            row["listed_pairs"] for row in affected
        ),
    }, rows


def csv_file(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(cache, raw, base, touched, high, edit, out):
    target, lines, spans = population(cache)
    n = len(target)
    rg = valid(raw)
    ls = locate(base, rg | touched, target, tile=24)
    uv, forward = witnesses(ls, target)
    exact = project(base, uv)
    require(
        np.max(np.abs(exact - forward)) < GUARD
        and np.max(np.abs(exact - target)) < 0.002 - GUARD,
        "Round trip mismatch",
    )
    require(
        np.array_equal(np.round(exact / 4, 3), target / 4),
        "Decimal round trip mismatch",
    )
    lo, hi = group_bounds(
        ls.owner, ls.cell + ls.offsets, ls.cell + ls.offsets + ls.width, n
    )
    require(np.max(hi - lo) < 0.001, "Nonlocal or ambiguous UV match")
    on_raw = support(rg, ls, n)
    require(support(rg | edit, ls, n).all(), "Missing source samples")
    next_corners = subcorners(high, ls)
    low, top = displacement_bounds(base, high, ls, n)
    require(
        np.all(top[on_raw] == 0) and np.all(low[~on_raw] > 0),
        "Unstable support or movement",
    )
    a, b = low * MICRONS, top * MICRONS
    reproduced = project(high, uv)
    moved = np.linalg.norm(exact - reproduced, axis=1) * MICRONS
    require(
        np.all((moved >= a - 1.0e-7) & (moved <= b + 1.0e-7)),
        "Witness escaped displacement bounds",
    )
    stats, rows = line_stats(spans, lines, on_raw)
    info = {
        "upstream": UPSTREAM,
        "inputs": {x: h for x, h in FILES.values()},
        "points": n,
        "round_trip": len(uv),
        "max_roundtrip_component_voxels": float(np.max(np.abs(exact - target))),
        "max_uv_width_cells": (hi - lo).max(axis=0).tolist(),
        "intact_raw": int(on_raw.sum()),
        "intact_on_source": n,
        "intact_on_bridge": n,
        "changed": int((~on_raw).sum()),
        "enclosures": len(ls.owner),
        "all_lower_um": summary(a),
        "all_upper_um": summary(b),
        "changed_lower_um": summary(a[~on_raw]),
        "changed_upper_um": summary(b[~on_raw]),
        "max_displacement_interval_um": float((b - a).max()),
        "above_um": {
            str(t): [int((a > t).sum()), int((b > t).sum())]
            for t in (1, 2.4, 5, 10, 20, 50)
        },
        "lines": stats,
    }
    csv_file(out / "collections.csv", rows)
    entries = []
    for row, s in zip(rows, spans, strict=True):
        for j in range(s.start, s.stop):
            entries.append(
                {
                    "name": row["name"],
                    "point_in_line": j - s.start,
                    "raw_supported": int(on_raw[j]),
                    "minimum_um": a[j],
                    "maximum_um": b[j],
                    "witness_r": uv[j, 0],
                    "witness_c": uv[j, 1],
                    "r_low": lo[j, 0],
                    "r_high": hi[j, 0],
                    "c_low": lo[j, 1],
                    "c_high": hi[j, 1],
                }
            )
    csv_file(out / "points.csv", entries)
    boxes = [
        group_bounds(ls.owner, *frame(corners), n)
        for corners in (ls.corners, next_corners)
    ]
    # The returned bounds are for changed samples only.
    return info, [(lo[~on_raw] - GUARD, hi[~on_raw] + GUARD) for lo, hi in boxes]


def run(cache, inkwind, out, field=None):
    require(not out.exists(), "Use a fresh output folder")
    raw, high, edit, columns = prepare(cache)
    base, touched, typical = bridge(raw)
    joint = edit & touched
    require(
        touched.sum() == 713520 and edit.sum() == 716048 and joint.sum() == 711600,
        "Unexpected fill counts",
    )
    out.mkdir(parents=True)
    stats, boxes = analyze(inkwind, raw, base, touched, high, edit, out)
    movement = np.linalg.norm(base[joint] - high[joint], axis=1) * MICRONS
    stats["vertices"] = {
        "spacing_voxels": typical,
        "bridge_only": int((touched & ~edit).sum()),
        "source_only": int((edit & ~touched).sum()),
        "common": summary(movement),
        "over_fifty_um": int((movement > 50).sum()),
    }
    if field is not None:
        from tracks.field import evaluate

        stats["field"] = evaluate(field, boxes, base, high, joint, columns, out)
    (out / "metrics.json").write_text(
        json.dumps(stats, allow_nan=False, sort_keys=True, indent=2) + "\n"
    )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, required=True, help="Mesh cache from the addendum"
    )
    p.add_argument(
        "--inkwind",
        type=Path,
        required=True,
        help="Separate cache for two public JSON files",
    )
    p.add_argument("--field", type=Path, help="Optional Lasagna cache. Roughly 1 GiB.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    m = run(args.cache, args.inkwind, args.out, args.field)
    print(
        f"{m['round_trip']} rounded points reproduced on the chord mesh, {m['changed']} require newly supported stencils."
    )
