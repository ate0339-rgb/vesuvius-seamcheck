"""Reproduce the two-pair study or independently screen the public catalog.

Only code, derived statistics and source identifiers ship with this package.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import tifffile

from .grid import Mismatch, holdout, load_grid, repair, select, transfer4

URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PARIS = "PHercParis4/segments/20260623143441-w038-045/mesh/"
HERC = (
    "PHerc1667/segments/20260612121456-w011_20260108140509268"
    "_merged_v4_flatboi_straightened_v4/mesh/"
)
HIGH = PARIS + "20260623143441-on-20260411134726-2.4um.tifxyz/"
NATIVE = HERC + "20260612121456-on-20231117161658-7.91um.tifxyz/"
JULY = (
    "PHercParis4/segments/20260701183126-w038-045/mesh/"
    "20260701183126-on-20260411134726-2.4um.tifxyz/"
)
T2 = [
    HERC + "20260612121456-on-" + s + "-t2.tifxyz/"
    for s in ("20251217075048-2.399um", "20260323082859-1.129um")
]
NORM = "intermediate/tifxyz_normalized/"
FLAT = "intermediate/tifxyz_flattened/"


def digest(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(cache, key, missing_ok=False, max_bytes=300_000_000):
    """Fetch only named public objects, bound response sizes, and save atomically."""
    if (
        not re.fullmatch(r"[a-zA-Z0-9_./+ -]+", key)
        or key.startswith("/")
        or any(p in ("", ".", "..") for p in key.split("/"))
    ):
        raise ValueError("Invalid object key")
    file = cache / key
    if file.is_file():
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(file.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(URL + key, timeout=(10, 50), stream=True) as r:
                if r.status_code == 404 and missing_ok:
                    return None
                r.raise_for_status()
                if int(r.headers.get("content-length", 0)) > max_bytes:
                    raise ValueError("Object larger than safety limit")
                with tmp.open("wb") as fp:
                    for chunk in r.iter_content(2**18):
                        if fp.tell() + len(chunk) > max_bytes:
                            raise ValueError("Download exceeds safety limit")
                        fp.write(chunk)
            tmp.replace(file)
            return file
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            tmp.unlink(missing_ok=True)


def catalog(cache):
    file = fetch(cache, "metadata.json", max_bytes=500_000_000)
    with file.open("rb") as f:
        opener = gzip.open if f.read(2) == b"\x1f\x8b" else open
    # Stream over pretty-printed object keys instead of loading all metadata.
    with opener(file, "rt", encoding="utf-8") as stream:
        pattern = re.compile(
            r'"path"\s*:\s*"([^"]+/segments/[^/]+/mesh/intermediate/tifxyz_normalized/)"'
        )
        paths = sorted({m[1] for line in stream for m in pattern.finditer(line)})
    if not paths:
        raise ValueError("No normalized meshes in metadata. Check catalog format.")
    return paths


def scan(cache, report, workers=3):
    """Inventory normalized grids. A clean flag does not imply a healthy mesh."""
    paths = catalog(cache)

    def summary(key):
        checksums = []
        for c in "xyz":
            file = fetch(cache, key + c + ".tif")
            plane = tifffile.imread(file)
            checksums.append(digest(file))
            live = np.isfinite(plane) & (plane != -1)
            if c == "x":
                mask = live.copy()
                union = live.copy()
            else:
                if live.shape != mask.shape:
                    raise Mismatch("Axis shapes disagree: " + key)
                mask &= live
                union |= live
            del plane
        record = [
            key,
            *checksums,
            *mask.shape,
            int(mask.sum()),
            int((mask ^ union).sum()),
        ]
        for matrix in (mask, mask.T):
            gaps, indices = select(matrix)
            record += [len(indices), int(gaps.sum())]
        return record

    report.parent.mkdir(parents=True, exist_ok=True)
    with (
        report.open("x", newline="") as f,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            [
                "normalized_prefix",
                "x_sha256",
                "y_sha256",
                "z_sha256",
                "height",
                "width",
                "valid_xyz",
                "partial",
                "columns",
                "column_cells",
                "rows",
                "row_cells",
            ]
        )
        for row in pool.map(summary, paths):
            wr.writerow(row)
            if max(row[-4], row[-2]) >= 3:
                print(f"{row[0]}: {row[-4]} columns and {row[-2]} rows")
    print(f"Scanned {len(paths)} XYZ grids.")


def pair(cache, key, manifest):
    for channel in "xyz":
        path = key + channel + ".tif"
        manifest[path] = digest(fetch(cache, path))
    return load_grid(cache / key)


def save_copy(outdir, grid, edited):
    """Only new, standalone coordinate rasters. Never overwrite the input."""
    outdir.mkdir(parents=True, exist_ok=False)
    for i, axis in enumerate("xyz"):
        path = outdir / (axis + ".tif")
        tifffile.imwrite(path, grid[..., i], photometric="minisblack", metadata=None)
        if not np.array_equal(
            tifffile.memmap(path).view("uint32"), grid[..., i].view("uint32")
        ):
            raise ValueError("Write verification failed")
    tifffile.imwrite(outdir / "edited.tif", edited.astype(np.uint8), metadata=None)


def study(cache, out, write=False, ct=False, inspect=False):
    refs, data = {}, {}
    out.mkdir(exist_ok=False, parents=True)
    for name, base in (("PHercParis4", PARIS), ("PHerc1667", HERC)):
        n = pair(cache, base + NORM, refs)
        f = pair(cache, base + FLAT, refs)
        fixed, gain, info = repair(n, f)
        info["holdout"], controls = holdout(n, f, info["columns"], return_controls=True)
        info["normalized_prefix"] = base + NORM
        info["flattened_prefix"] = base + FLAT
        if write:
            save_copy(out / name / "normalized", fixed, gain)
        if base == PARIS:
            old = pair(cache, HIGH, refs)
            high, diff, info["hires"] = transfer4(n, fixed, old)
            if write:
                save_copy(out / name / "native-4x", high, diff)
            if ct:
                from .trace import verify_strips

                info["ct"] = verify_strips(
                    cache, high, diff, info["columns"], refs, out, inspect
                )
            del old, high, diff
            jf = fetch(cache, JULY + "x.tif")
            refs[JULY + "x.tif"] = digest(jf)
            # Test directly for recurring width-eight runs in the later X export.
            x = tifffile.memmap(jf)
            m = (x != -1) & np.isfinite(x)
            edges = np.diff(np.pad((~m).astype("i1"), ((0, 0), (1, 1))), axis=1)
            start = np.where(edges == 1)[1]
            stop = np.where(edges == -1)[1]
            hits = (start > 0) & (stop < m.shape[1]) & (stop - start == 8)
            info["july_repeated_width8_x"] = int(
                np.sum(np.bincount(start[hits]) >= len(m) / 10)
            )
            del m, edges, x
        else:
            release = pair(cache, NATIVE, refs)
            info["native_release_equal"] = bool(
                np.array_equal(release.view("uint32"), n.view("uint32"))
            )
            if not info["native_release_equal"]:
                raise Mismatch("7.91 micron reference changed.")
            from .register import REGISTRATION, SCANS, FixedToMoving, register

            info["other_releases"] = {}
            maps = []
            for key, tfm, volume in zip(T2, REGISTRATION, SCANS, strict=True):
                path = fetch(cache, tfm, max_bytes=1_000_000)
                refs[tfm] = digest(path)
                maps.append(FixedToMoving(json.loads(path.read_text())))
                header = fetch(cache, volume + ".zarray", max_bytes=100_000)
                refs[volume + ".zarray"] = digest(header)
                shape = json.loads(header.read_text())["shape"]
                alt = pair(cache, key, refs)
                restored, edits, audit = register(n, fixed, alt, maps, shape, controls)
                audit["transform_chain"] = REGISTRATION[: len(maps)]
                audit["scan_prefix"] = volume
                if ct:
                    from .trace import check_centers

                    audit["ct_centers"] = check_centers(
                        cache, volume, restored, edits, refs
                    )
                if write:
                    save_copy(
                        out / name / key.rstrip("/").split("/")[-1], restored, edits
                    )
                info["other_releases"][key] = audit
                del alt, restored, edits
        data[name] = info
        print(name, info["restored"], "normalized vertices restored")
    for file, obj in (("audit.json", data), ("checksums.json", refs)):
        (out / file).write_text(
            json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
