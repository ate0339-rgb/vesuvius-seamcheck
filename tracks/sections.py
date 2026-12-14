"""Reformat native CT slices through two intact endpoints and the selected repaired vertex."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from addendum.check import REFERENCE
from addendum.validate import require
from seamcheck.trace import CT, sample

from tracks.field import Volume, field_samples, stripes
from tracks.replay import MICRONS, bridge, prepare

WIDTH, HEIGHT = 301, 201
LABELS = ("largest", "loss", "gain", "july")


def plane(points, index):
    """Coordinates are native XYZ. The straight chord is on the central row."""
    require(
        points.shape == (10, 3) and np.isfinite(points).all() and 0 < index < 9,
        "Expected a full ten-vertex row",
    )
    start = points[0].astype(float)
    end = points[-1].astype(float)
    center = (start + end) / 2
    length = np.linalg.norm(end - start)
    require(0 < length < WIDTH - 1, "Endpoints do not fit")
    axis = (end - start) / length
    d = points[index] - center
    n = d - np.dot(axis, d) * axis
    height = np.linalg.norm(n)
    require(1e-6 < height < (HEIGHT - 1) / 2, "Degenerate or clipped cross section")
    second = n / height
    v, u = np.mgrid[-(HEIGHT // 2) : HEIGHT // 2 + 1, -(WIDTH // 2) : WIDTH // 2 + 1]
    positions = center[None, None, :] + u[:, :, None] * axis - v[:, :, None] * second
    corners = np.asarray([start, end, start + (end - start) * index / 9, points[index]])
    xy = np.column_stack(
        (
            (corners - center) @ axis + WIDTH // 2,
            HEIGHT // 2 - (corners - center) @ second,
        )
    )
    require(
        np.allclose(
            center
            + (xy[:, 0:1] - WIDTH // 2) * axis
            - (xy[:, 1:2] - HEIGHT // 2) * second,
            corners,
            rtol=0,
            atol=1e-7,
        ),
        "Plane transform mismatch",
    )
    require(
        np.all(xy >= 0) and np.all(xy < np.array([WIDTH, HEIGHT])),
        "Marker outside CT slice",
    )
    return positions.transpose(2, 0, 1)[::-1], xy


def pick(base, high, mask, volume):
    r, c = np.where(mask)
    a, b = base[mask], high[mask]
    shifts = np.linalg.norm(a - b, axis=1) * MICRONS
    hard = np.flatnonzero(shifts > 50)
    require(len(hard) > 1, "No tail to inspect")
    f = field_samples(volume, np.concatenate((a[hard], b[hard]))).reshape(
        2, len(hard), 2
    )
    change = f[1, :, 1] - f[0, :, 1]
    info = json.loads(REFERENCE.read_text())
    rr, cc = info["july_main"]["worst_june_rc"]
    july = np.flatnonzero((r == rr) & (c == cc))
    require(len(july) == 1, "July control not shared")
    ids = [int(shifts.argmax()), hard[change.argmin()], hard[change.argmax()], july[0]]
    require(len(set(ids)) == 4, "Selection changed")
    return list(zip(r[ids].tolist(), c[ids].tolist(), strict=True))


def inspect(cache, field, out):
    require(not out.exists(), "Use a fresh folder")
    raw, high, edit, cols = prepare(cache)
    base, touched, _ = bridge(raw)
    vol = Volume(field)
    selected = pick(base, high, edit & touched, vol)
    manifest = {}
    records = []
    slices = {}
    for label, (r, c) in zip(LABELS, selected, strict=True):
        left = int(stripes(np.array([c]), cols)[0]) - 1
        points = high[r, left : left + 10].astype(float)
        loc, xy = plane(points, c - left)
        require(
            np.all(edit[r, left + 1 : left + 9])
            and not edit[r, left]
            and not edit[r, left + 9],
            "Invalid stripe",
        )
        require(
            np.array_equal(raw[r, [left, left + 9]], points[[0, 9]]), "Anchors moved"
        )
        require(
            np.allclose(
                base[r, c],
                points[0] + (points[-1] - points[0]) * (c - left) / 9,
                rtol=0,
                atol=1e-7,
            ),
            "Chord mismatch",
        )
        raw_slice, absent = sample(cache, CT, loc, manifest)
        require(
            not absent
            and raw_slice.shape == (HEIGHT, WIDTH)
            and np.isfinite(raw_slice).all(),
            "Missing CT samples",
        )
        data = np.rint(raw_slice).astype(np.uint8)
        slices[label] = data
        oldnew = np.vstack((base[r, c], high[r, c]))
        field_values = field_samples(vol, oldnew)
        records.append(
            {
                "key": label,
                "row": r,
                "col": c,
                "left": left,
                "chord_source_um": float(
                    np.linalg.norm(oldnew[1] - oldnew[0]) * MICRONS
                ),
                "linear_cos": field_values[:, 1].tolist(),
                "nearest_cos": field_values[:, 0].tolist(),
                "markers": xy.tolist(),
                "contrast": np.quantile(data, [0.01, 0.99]).tolist(),
                "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
            }
        )
    out.mkdir(parents=True)
    np.savez_compressed(out / "sections.npz", **slices)
    metrics = {"ct": manifest, "field": vol.digest(), "sections": records}
    (out / "sections.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "field", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    config = p.parse_args()
    data = inspect(config.cache, config.field, config.out)
    for r in data["sections"]:
        print(
            r["key"],
            r["row"],
            r["col"],
            round(r["chord_source_um"], 2),
            r["contrast"],
            flush=True,
        )
