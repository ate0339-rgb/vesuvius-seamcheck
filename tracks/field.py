"""Read the published Lasagna cosine field as a diagnostic, never as a truth label."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import imagecodecs
import numpy as np
from addendum.validate import require
from seamcheck.study import fetch

from tracks.replay import MICRONS, csv_file

P = "PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c_cos.ome.zarr/"
SHAPE = (9473, 4087, 4087)
STEPS = np.asarray(list(np.ndindex((2, 2, 2))), dtype=np.int32)
META = {
    "shape": list(SHAPE),
    "chunks": [64] * 3,
    "dtype": "|u1",
    "fill_value": 0,
    "order": "C",
    "filters": None,
    "dimension_separator": "/",
    "compressor": {
        "id": "blosc",
        "cname": "zstd",
        "clevel": 3,
        "shuffle": 1,
        "blocksize": 0,
    },
    "zarr_format": 2,
}


def formats(m, a):
    require(m == META, "Unexpected volume encoding")
    fields = a["multiscales"][0]
    require(
        fields["name"] == "cos" and [x["name"] for x in fields["axes"]] == list("zyx"),
        "Unexpected field axes",
    )
    ds = [
        d["coordinateTransformations"] for d in fields["datasets"] if d["path"] == "3"
    ]
    require(
        ds == [[{"type": "scale", "scale": [8, 8, 8]}]], "Unexpected level or transform"
    )


class Volume:
    def __init__(self, cache):
        self.cache = Path(cache)
        self.hashes = {}
        self.size = 0
        formats(json.loads(self.read("3/.zarray")), json.loads(self.read(".zattrs")))
        self.block = functools.lru_cache(maxsize=192)(self.decode)

    def read(self, key):
        path = fetch(self.cache, P + key, max_bytes=270000)
        require(0 < path.stat().st_size <= 270000, "Unexpected compressed object size")
        data = path.read_bytes()
        sig = hashlib.sha256(data).hexdigest()
        if key not in self.hashes:
            self.size += len(data)
        require(self.hashes.setdefault(key, sig) == sig, "Chunk changed during run")
        return data

    def decode(self, k):
        data = self.read("3/" + "/".join(map(str, k)))
        raw = imagecodecs.blosc_decode(data, out=64**3)
        require(len(raw) == 64**3, "Unexpected Blosc size")
        return np.frombuffer(raw, dtype=np.uint8).reshape((64,) * 3)

    def digest(self):
        encoding = json.dumps(
            self.hashes, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
        return {
            "chunks": len(self.hashes) - 2,
            "bytes_including_metadata": self.size,
            "manifest": hashlib.sha256(encoding).hexdigest(),
        }


def field_samples(vol, xyz, shape=SHAPE):
    """Nearest as in inkwind, plus a sensitivity check by trilinear interpolation.

    Group by the chunk of the floor coordinate. Across a chunk boundary only
    fetch the required neighboring samples. No padding or synthetic zero fill.
    """
    require(
        xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) > 0 and np.isfinite(xyz).all(),
        "Invalid points",
    )
    zyx = xyz[:, ::-1].astype(float) / 8
    require(
        np.min(zyx) >= 0 and np.all(zyx.max(axis=0) < np.array(shape) - 1),
        "Query outside field",
    )
    lower = np.floor(zyx).astype(np.int32)
    codes = np.ravel_multi_index((lower // 64).T, tuple((n + 63) // 64 for n in shape))
    order = np.argsort(codes, kind="stable")
    edges = np.flatnonzero(np.diff(codes[order])) + 1
    values = np.zeros((len(xyz), 2), float)
    for group in np.split(order, edges):
        first = lower[group[0]] // 64
        local = lower[group] % 64
        where = local[:, None, :] + STEPS[None, :, :]
        safe = where % 64
        border = np.any(where >= 64, axis=2)
        vals = vol.block(tuple(first))[tuple(np.moveaxis(safe, 2, 0))]
        if border.any():
            rr, cc = np.nonzero(border)
            offset = where[rr, cc] // 64
            flag = offset @ np.array([4, 2, 1])
            for code in np.unique(flag):
                mask = flag == code
                y, x = rr[mask], cc[mask]
                tile = vol.block(tuple(first + STEPS[code]))
                vals[y, x] = tile[tuple(safe[y, x].T)]
        weights = zyx[group] - lower[group]
        values[group, 1] = np.sum(
            np.prod(
                np.where(
                    STEPS[None, :, :], weights[:, None, :], 1 - weights[:, None, :]
                ),
                axis=2,
            )
            * vals,
            axis=1,
        )
        rounded = np.rint(zyx[group]).astype(np.int32) - lower[group]
        values[group, 0] = vals[np.arange(len(group)), rounded @ np.array([4, 2, 1])]
    return values / 255.0


def compare(a, b):
    require(
        a.ndim == b.ndim == 1
        and a.shape == b.shape
        and len(a) > 0
        and np.isfinite(a).all()
        and np.isfinite(b).all(),
        "Invalid field comparison",
    )
    delta = b - a
    return {
        "n": len(a),
        "medians": [float(np.median(v)) for v in (a, b)],
        "at_least_half": [int((v >= 0.5).sum()) for v in (a, b)],
        "below_point_three": [int((v < 0.3).sum()) for v in (a, b)],
        "up_across_half": int(((a < 0.5) & (b >= 0.5)).sum()),
        "down_across_half": int(((a >= 0.5) & (b < 0.5)).sum()),
        "mean_source_minus_chord": float(delta.mean()),
        "up_equal_down": [int(m.sum()) for m in (delta > 0, delta == 0, delta < 0)],
    }


def check_boxes(vol, boxes):
    # For a rectangular enclosure strictly within a voxel cell, all
    # trilinear values are bounded by the eight values at the corners.
    bounded = []
    for lo, hi in boxes:
        require(
            np.array_equal(np.floor(lo / 8), np.floor(hi / 8))
            and np.array_equal(np.rint(lo / 8), np.rint(hi / 8)),
            "Ambiguous sample indices",
        )
        corners = np.where(STEPS[None, :, :], hi[:, None, :], lo[:, None, :]).reshape(
            -1, 3
        )
        values = field_samples(vol, corners).reshape(-1, 8, 2)
        require(np.all(np.ptp(values[:, :, 0], axis=1) == 0), "Unstable nearest lookup")
        bounds = np.stack((values.min(1), values.max(1)))
        bounded.append(bounds)
    a, b = bounded
    answer = {"nearest": compare(a[0, :, 0], b[0, :, 0])}

    # At these strict interior boxes, account for uncertainty in original UV.
    # The low and high endpoints are bounds and are not representative scores.
    def ranges(q):
        z = q[:, :, 1]
        return {
            "median_range": [float(v) for v in np.median(z, axis=1)],
            "at_least_half_range": [
                int((z[0] >= 0.5 + 1e-12).sum()),
                int((z[1] >= 0.5 - 1e-12).sum()),
            ],
            "below_point_three_range": [
                int((z[1] < 0.3 - 1e-12).sum()),
                int((z[0] < 0.3 + 1e-12).sum()),
            ],
        }

    answer["linear_bounds"] = {
        "chord": ranges(a),
        "source": ranges(b),
        "source_minus_chord_mean_range": [
            float((b[0, :, 1] - a[1, :, 1]).mean()),
            float((b[1, :, 1] - a[0, :, 1]).mean()),
        ],
    }
    return answer


def stripes(c, columns):
    starts = np.sort(4 * np.asarray(columns) - 2)
    i = np.searchsorted(starts, c, side="right") - 1
    require(
        np.min(i) >= 0 and np.max(c - starts[i]) < 8,
        "Common set outside recurring stripes",
    )
    return starts[i]


def summarize(values, idx, large):
    results = {}
    rows = []
    A, B = values
    for k, name in enumerate(("nearest", "trilinear")):
        a, b = A[:, k], B[:, k]
        delta = b - a
        full = compare(a, b)
        results[name] = {"all": full, "over_fifty_um": compare(a[large], b[large])}
        total = delta.sum()
        leave = []
        for stripe in np.unique(idx):
            mask = idx == stripe
            x, y = a[mask], b[mask]
            leave.append(float((total - delta[mask].sum()) / (len(a) - len(x))))
            r = compare(x, y)
            rows.append(
                {
                    "first_col": int(stripe),
                    "sampler": name,
                    "n": len(x),
                    "chord_at_least_half": r["at_least_half"][0],
                    "source_at_least_half": r["at_least_half"][1],
                    "chord_below_point_three": r["below_point_three"][0],
                    "source_below_point_three": r["below_point_three"][1],
                    "gain": r["mean_source_minus_chord"],
                    "over_fifty_um": int(large[mask].sum()),
                }
            )
        results[name]["mean_gain_without_one_stripe"] = [min(leave), max(leave)]
        results[name]["positive_mean_stripes"] = sum(
            int(r["gain"] > 0) for r in rows if r["sampler"] == name
        )
    return results, rows


def evaluate(cache, boxes, old, new, joint, columns, out):
    vol = Volume(cache)
    result = {"published_samples": check_boxes(vol, boxes)}
    x, y = old[joint], new[joint]
    m = np.linalg.norm(x - y, axis=1) * MICRONS
    idx = stripes(np.nonzero(joint)[1], columns)
    vals = field_samples(vol, np.concatenate((x, y))).reshape(2, len(x), 2)
    result["common_vertices"], rows = summarize(vals, idx, m > 50)
    csv_file(out / "field-by-stripe.csv", rows)
    i = int(m.argmax())
    r, c = np.nonzero(joint)
    result["largest_shift"] = {
        "june_rc": [int(r[i]), int(c[i])],
        "um": float(m[i]),
        "nearest": vals[:, i, 0].tolist(),
        "linear": vals[:, i, 1].tolist(),
    }
    result["input"] = vol.digest()
    (out / "field-files.json").write_text(
        json.dumps(vol.hashes, sort_keys=True, indent=2) + "\n"
    )
    return result
