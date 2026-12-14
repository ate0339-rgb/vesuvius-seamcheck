"""Measure surface intensity across three stripes using public Zarr v2 objects.

This reproduces the central layer only, using an independent trilinear sampler.
No volume, waveform, text, labels or imagery is written to the report.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates

from .grid import Mismatch, valid
from .study import digest, fetch

CT = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/"
SURFACE = (
    "PHercParis4/segments/20260623143441-w038-045/surface-volumes/"
    "2.4um-0.22m-78keV-volume-20260411134726.zarr/0/"
)


def sample(cache, prefix, coords, manifest):
    meta = fetch(cache, prefix + ".zarray")
    manifest[prefix + ".zarray"] = digest(meta)
    attrs = json.loads(meta.read_text())
    if not (
        attrs["order"] == "C"
        and attrs["compressor"] is None
        and not attrs["filters"]
        and attrs["dtype"] == "|u1"
        and attrs["zarr_format"] == 2
        and attrs["dimension_separator"] == "/"
        and attrs["fill_value"] == 0
    ):
        raise Mismatch("Unexpected Zarr encoding")
    shape = np.asarray(attrs["chunks"])
    lower = coords.min(axis=(1, 2))
    upper = coords.max(axis=(1, 2))
    if np.any(lower < 0) or np.any(upper + 1 >= attrs["shape"]):
        raise Mismatch("Out-of-volume coordinates")
    lo = lower.astype(int) // shape
    hi = (upper.astype(int) + 1) // shape + 1
    if np.prod(hi - lo) > 60 or np.prod(shape * (hi - lo)) > 130_000_000:
        raise Mismatch("Unexpectedly large window")
    ids = [i + lo for i in np.ndindex(tuple(hi - lo))]
    canvas = np.zeros(tuple(shape * (hi - lo)), dtype=np.uint8)
    absent = []

    def get(index):
        k = prefix + "/".join(str(int(a)) for a in index)
        return k, fetch(cache, k, missing_ok=prefix == SURFACE, max_bytes=4_000_000)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for (key, file), index in zip(pool.map(get, ids), ids, strict=True):
            if file is None:
                # A missing Zarr object reads as fill_value, not as a measured zero.
                absent.append(key)
                continue
            manifest[key] = digest(file)
            start = (index - lo) * shape
            chunk = np.fromfile(file, dtype=np.uint8).reshape(tuple(shape))
            canvas[
                tuple(slice(i, i + j) for i, j in zip(start, shape, strict=True))
            ] = chunk
    local = coords - (lo * shape)[:, None, None]
    order = 1 if prefix == CT else 0
    return map_coordinates(canvas, local, order=order, output=np.float32), absent


def verify_strips(cache, high, diff, columns, manifest, out=None, inspect=False):
    patches = []
    results = []
    for col in (columns[0], columns[len(columns) // 2], columns[-1]):
        # Native release has 20 pixels per mesh step. Sample a fixed transverse
        # strip around the first newly available high-resolution column.
        x0, y0 = 4 * col - 2, 1200
        area = high[y0 - 2 : y0 + 3, x0 - 6 : x0 + 14]
        if not valid(area).all() or not diff[y0, x0]:
            raise Mismatch("Unexpected geometry in strip")
        rr, cc = np.mgrid[-20:21, -80:241]
        positions = np.stack(
            [
                map_coordinates(
                    a, [rr / 20 + 2, cc / 20 + 6], order=1, output=np.float64
                )
                for a in area.transpose(2, 0, 1)
            ]
        )
        ij = np.stack([np.full_like(rr, 54), rr + 20 * y0, cc + 20 * x0])
        old, absent = sample(cache, SURFACE, ij, manifest)
        ct, _ = sample(cache, CT, positions[::-1], manifest)
        patches.append((col, old, ct, positions))
        # Use pixels in the center of the gap and untouched flanks. Leave out
        # the transition (edge stencil) rather than infer geometry from brightness.
        center = (cc >= 0) & (cc < 160)
        flank = (cc < -40) | (cc >= 200)
        match = np.corrcoef(old[flank], ct[flank])[0, 1]
        results.append(
            {
                "normalized_col": int(col),
                "native_col": x0,
                "row": y0,
                "missing_reference_chunks": absent,
                "core_n": int(center.sum()),
                "published_core_nonzero": int(np.count_nonzero(old[center])),
                "resampled_core_nonzero": int(np.count_nonzero(ct[center])),
                "ct_core_median": round(float(np.median(ct[center])), 3),
                "flank_n": int(flank.sum()),
                "flank_pearson_r": round(float(match), 6),
                "flank_median_abs_difference": round(
                    float(np.median(np.abs(ct[flank] - old[flank]))), 4
                ),
            }
        )
    if out is not None:
        from .review import aggregate, review

        aggregate(out / "profiles.csv", patches)
        if inspect:
            review(cache, out, patches, manifest)
    return results


def check_centers(cache, volume, restored, edits, manifest):
    """Probe the median in-volume edited row of each column. No brightness filtering."""
    header = json.loads(fetch(cache, volume + ".zarray").read_text())
    if not (
        header["order"] == "C"
        and header["compressor"] is None
        and not header["filters"]
        and header["dtype"] == "|u1"
        and header["zarr_format"] == 2
        and header["dimension_separator"] == "/"
        and header["fill_value"] == 0
        and header["chunks"] == [128, 128, 128]
    ):
        raise Mismatch("Unexpected CT encoding")
    chunks = np.asarray(header["chunks"])
    ids = []
    for col in np.where(edits.any(axis=0))[0]:
        rows = np.flatnonzero(edits[:, col])
        row = rows[len(rows) // 2]
        pt = np.rint(restored[row, col][::-1]).astype(int)
        prefix = volume + "/".join(str(int(i)) for i in pt // chunks)
        ids.append((prefix, tuple(pt % chunks)))
    if not 1 <= len(ids) <= 100:
        raise Mismatch("Unexpected number of columns to probe")

    def read(key):
        path = fetch(cache, key, missing_ok=True, max_bytes=int(chunks.prod()))
        if path is None:
            return key, None, None
        return key, path, digest(path)

    found = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key, path, sha in pool.map(read, sorted({i[0] for i in ids})):
            if path is not None:
                manifest[key] = sha
                found[key] = path
    vals = []
    for key, ijk in ids:
        if key in found:
            chunk = np.memmap(found[key], mode="r", dtype=np.uint8, shape=tuple(chunks))
            vals.append(int(chunk[ijk]))
    return {
        "eligible_columns": len(ids),
        "existing_chunk_samples": len(vals),
        "missing_chunk_samples": len(ids) - len(vals),
        "nonzero": int(np.count_nonzero(vals)),
        "median_of_present": float(np.median(vals)) if vals else None,
    }
