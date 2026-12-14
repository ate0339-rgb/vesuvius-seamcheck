"""Project public 3D ink scores onto repaired June coordinates. No model fitting."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path

import imagecodecs
import numpy as np
from seamcheck.grid import repair, sample4, transfer4, valid
from seamcheck.study import FLAT, HIGH, NORM, PARIS, fetch, pair

from addendum.validate import masked_replay, require

MODEL = "20260411134726-ink3d-20260428123845-v3-78k-fullsup"
VOLUME = f"PHercParis4/representations/predictions/ink-3d/{MODEL}.zarr/2/"
IMAGE = (
    "PHercParis4/segments/20260623143441-w038-045/ink-detection/"
    f"PHercParis4-20260623143441-2.4um-0.22m-78keV-volume-{MODEL}-L2-3d-ink-max.zarr/0/"
)
SHARD = 46
FIRST = 128 * SHARD
HEIGHT = 128
DX = np.arange(-111, 145)
OFFSETS = np.arange(-5, 6, dtype=np.float32)
CORE = (DX >= -8) & (DX <= 41)
SHAPE = (18946, 8174, 8174)
JUNE_SHAPE = (11880, 46340)


def public_bytes(cache, key, refs, limit):
    file = fetch(cache, key, max_bytes=limit)
    require(0 < file.stat().st_size <= limit, "Unexpected public object size")
    data = file.read_bytes()
    refs[key] = hashlib.sha256(data).hexdigest()
    return data


def check_formats(v, im):
    """Use only the named sparse-free, interior data windows in this experiment."""
    require(
        tuple(v["shape"]) == SHAPE
        and v["chunks"] == [256] * 3
        and v["compressor"]["id"] == "blosc"
        and v["zarr_format"] == 2
        and v["order"] == "C"
        and v["dtype"] == "|u1"
        and not v["filters"]
        and v["dimension_separator"] == "/",
        "Unexpected 3D encoding",
    )
    (codec,) = im["codecs"]
    cfg = codec["configuration"]
    require(
        im["zarr_format"] == 3
        and tuple(im["shape"]) == JUNE_SHAPE
        and im["data_type"] == "uint8"
        and im["chunk_grid"]["configuration"]["chunk_shape"] == [128, 47104]
        and im["chunk_key_encoding"]["name"] == "default"
        and codec["name"] == "sharding_indexed"
        and cfg["index_location"] == "end"
        and cfg["chunk_shape"] == [128, 2048]
        and [x["name"] for x in cfg["codecs"]] == ["bytes", "zstd"]
        and cfg["index_codecs"]
        == [{"name": "bytes", "configuration": {"endian": "little"}}],
        "Unexpected 2D encoding",
    )


def image_row(blob):
    """One complete 128-row shard. Require all subchunks and exact decoded sizes."""
    n = 23
    end = len(blob) - n * 16
    require(end > 0, "Truncated shard")
    index = np.frombuffer(blob[end:], dtype="<u8").reshape(n, 2)
    blocks = []
    for offset, size in index:
        start = int(offset)
        stop = start + int(size)
        require(0 <= start < stop <= end, "Missing or invalid subchunk")
        data = imagecodecs.zstd_decode(blob[start:stop], out=128 * 2048)
        blocks.append(np.frombuffer(data, dtype=np.uint8).reshape(128, 2048))
    return np.hstack(blocks)[:, : JUNE_SHAPE[1]]


def readers(cache, refs):
    m1 = json.loads(public_bytes(cache, VOLUME + ".zarray", refs, 100_000))
    m2 = json.loads(public_bytes(cache, IMAGE + "zarr.json", refs, 100_000))
    check_formats(m1, m2)
    baseline = image_row(public_bytes(cache, IMAGE + f"c/{SHARD}/0", refs, 10_000_000))

    @functools.lru_cache(maxsize=6)
    def read(index):
        key = VOLUME + "/".join(map(str, index))
        b = public_bytes(cache, key, refs, 20_000_000)
        data = imagecodecs.blosc_decode(b, out=256**3)
        return np.frombuffer(data, dtype=np.uint8).reshape((256,) * 3)

    return baseline, read


def mesh_axis(samples, tile):
    """Canvas origin, 4-pixel halo and 5 output samples per native mesh step."""
    start = samples // tile * tile
    first = np.float32(np.float32(start * 4 + 2) * np.float32(0.05) - 0.8)
    # Keep a single rounding after multiply + add, as on the reference platform.
    return np.float32(first + (samples - start + 4) * np.float64(np.float32(0.2)))


def unit(d):
    norm = np.sqrt(np.sum(d * d, axis=-1))
    require(np.isfinite(norm).all() and (norm > 0).all(), "Degenerate normal")
    return d * (np.float32(1) / norm)[..., None]


def geometry_patch(patch, xy_min, rows, cols):
    """Bilinear XYZ with nearest lattice normals. Coordinates are level-2 XYZ."""
    require(patch.dtype == np.float32 and valid(patch).all(), "Only complete windows")
    x = mesh_axis(cols, 2048) - int(xy_min[0])
    y = mesh_axis(rows, 128) - int(xy_min[1])
    for t, l in ((x, patch.shape[1]), (y, patch.shape[0])):
        nearest = np.floor(t + 0.5)
        require(
            nearest.min() >= 1 and nearest.max() < l - 1, "Insufficient stencil support"
        )
    u = x.astype(int)[None, :]
    v = y.astype(int)[:, None]
    a = (x - np.floor(x))[None, :, None]
    b = (y - np.floor(y))[:, None, None]
    p = patch[v, u] * (1 - a) + patch[v, u + 1] * a
    q = patch[v + 1, u] * (1 - a) + patch[v + 1, u + 1] * a
    xyz = (p * (1 - b) + q * b) / 4
    i = np.floor(y + 0.5).astype(int)[:, None]
    j = np.floor(x + 0.5).astype(int)[None, :]
    du = patch[i, j + 1] - patch[i, j - 1]
    dv = patch[i + 1, j] - patch[i - 1, j]
    normal = unit(unit(np.cross(du, dv)))
    return xyz, normal


def maximum_score(center, normal, read):
    """Use nearest voxels in 11 planes. Always address chunks in ZYX order."""
    direction = normal[..., ::-1][None, :, :, :]
    zyx = center[..., ::-1][None, :, :, :] + direction * OFFSETS[:, None, None, None]
    index = np.floor(zyx + 0.5).astype(np.int32)
    require(np.all(index >= 0) and np.all(index < SHAPE), "Out-of-volume samples")
    nchunks = tuple((i + 255) // 256 for i in SHAPE)
    codes = np.ravel_multi_index(np.moveaxis(index // 256, -1, 0), nchunks)
    keys = np.unique(codes)
    require(len(keys) <= 27, "Unexpectedly large sample region")
    values = np.zeros_like(codes, dtype=np.uint8)
    for k in keys:
        region = read(tuple(int(x) for x in np.unravel_index(k, nchunks)))
        selected = codes == k
        values[selected] = region[tuple(index[selected].T % 256)]
    return values.max(axis=0)


def project(patch, left, top, xx, read):
    yy = np.arange(FIRST, FIRST + HEIGHT)
    center, normal = geometry_patch(patch, (left, top), yy, xx)
    return maximum_score(center, normal, read)


def errors(ref, score):
    require(ref.shape == score.shape and ref.size > 0, "Bad comparison")
    delta = np.abs(ref.astype(float) - score.astype(float))
    return {
        "pixels": int(delta.size),
        "exact": int((delta == 0).sum()),
        "absolute_error_sum": int(delta.sum()),
        "mae": float(delta.mean()),
        "p95": float(np.quantile(delta, 0.95)),
        "maximum": int(delta.max()),
    }


def score_stats(scores):
    a = np.asarray(scores)
    return {
        "pixels": int(a.size),
        "nonzero": int(np.count_nonzero(a)),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "maximum": int(np.max(a)),
        "at_least_128": int((a >= 128).sum()),
    }


def control_grids(norm, flat, columns):
    trials = {}
    for side in (-5, 5):
        ids, _, _, grid, restored, _ = masked_replay(norm, flat, columns, side)
        trials[side] = (set(ids.tolist()), grid, restored)
    return trials


def held_out_patches(raw, start, top, bottom, masked, restored):
    """Rebuild the central eight positions in an intact local window."""
    left = start - 4
    rr, cc = np.mgrid[top:bottom, start : start + 8]
    # Only these rows influence this projection. All tested targets must have
    # lost their normalized support and have recovered it from the parent.
    col = (start + 2) // 4
    require(
        np.all(restored[(rr - 2) // 4, col] & restored[(rr - 2) // 4 + 1, col]),
        "Missing test support",
    )
    p = raw[top:bottom, left : start + 12].copy()
    require(valid(p).all(), "Contaminated control")
    line = p.copy()
    lo = line[:, 3:4].astype(float)
    hi = line[:, 12:13].astype(float)
    line[:, 4:12] = lo + (hi - lo) * (np.arange(1, 9)[:, None] / 9)
    p[:, 4:12] = sample4(masked, rr, cc)
    return p, line, left


def render(norm, flat, raw, high, edit, columns, ref, read):
    require(
        raw.shape[:2] == (2376, 9268) and ref.shape == (128, 46340),
        "Unexpected June grid",
    )
    controls = control_grids(norm, flat, columns)
    frames = []
    pairs = []
    per_control = []
    summaries = []
    for c in columns:
        c = int(c)
        start = 4 * c - 2
        top, bottom = FIRST // 5 - 6, (FIRST + 128) // 5 + 7
        left = start - 26
        patch = high[top:bottom, left : start + 34]
        xs = 5 * start + DX
        require(edit[1177:1205, start : start + 8].all(), "Incomplete central strip")
        before = ref[:, xs]
        after = project(patch, left, top, xs, read)
        frames.append((before, after))
        summary = {
            "column": c,
            "before": score_stats(before[:, CORE]),
            "after": score_stats(after[:, CORE]),
            "flanks": errors(before[:, ~CORE], after[:, ~CORE]),
        }
        summaries.append(summary)
        for side, (allowed, grid, restored) in controls.items():
            if c + side not in allowed:
                continue
            shift = start + 4 * side
            x2 = 5 * shift + DX[CORE]
            # Both methods see the original high-resolution flanks. The source fit
            # has no access to the target strip or to the published 2D scores.
            a, b, l = held_out_patches(raw, shift, 1177, 1205, grid, restored)
            src = project(a, l, 1177, x2, read)
            chord = project(b, l, 1177, x2, read)
            obs = ref[:, x2]
            pairs.append((obs, src, chord))
            per_control.append(
                {
                    "column": c + side,
                    "offset": side,
                    "source": errors(obs, src),
                    "chord": errors(obs, chord),
                }
            )
    old, new = np.asarray(frames).transpose(1, 0, 2, 3)
    truth, source, baseline = np.asarray(pairs).transpose(1, 0, 2, 3)
    better = np.mean(np.abs(source.astype(float) - truth), axis=(1, 2)) < np.mean(
        np.abs(baseline.astype(float) - truth), axis=(1, 2)
    )
    metrics = {
        "first_row": FIRST,
        "rows": HEIGHT,
        "columns": len(columns),
        "by_column": summaries,
        "core_width": int(CORE.sum()),
        "before": score_stats(old[:, :, CORE]),
        "after": score_stats(new[:, :, CORE]),
        "flanks": errors(old[:, :, ~CORE], new[:, :, ~CORE]),
        "controls": {
            "windows": len(pairs),
            "by_window": per_control,
            "lower_mae": int(better.sum()),
            "source": errors(truth, source),
            "chord": errors(truth, baseline),
        },
    }
    return metrics, old, new


def run(cache, out):
    require(not out.exists(), "Use a fresh output directory")
    refs = {}
    norm, flat, raw = [
        pair(cache, key, refs) for key in (PARIS + NORM, PARIS + FLAT, HIGH)
    ]
    fixed, _, info = repair(norm, flat)
    high, edits, _ = transfer4(norm, fixed, raw)
    ref, read = readers(cache, refs)
    metrics, old, new = render(norm, flat, raw, high, edits, info["columns"], ref, read)
    metrics.update(input_sha256=refs)
    out.mkdir(parents=True, exist_ok=False)
    (out / "projection.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    np.savez_compressed(
        out / "windows.npz", before=old, after=new, columns=info["columns"]
    )
    print(
        "Projected",
        metrics["columns"],
        "windows. Held-out exact pixels",
        metrics["controls"]["source"]["exact"],
    )
    print("Flank mismatches", metrics["flanks"]["pixels"] - metrics["flanks"]["exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    run(a.cache, a.out)
