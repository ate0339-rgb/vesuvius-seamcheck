"""Cross-scan support for the two published PHerc1667 r2 transforms.

Independent evaluation of the public volreg v1.3 formula, with coordinates
ordered x,y,z. Original scan data and transform parameters stay in the cache.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .grid import Mismatch, check_mesh, metrics, valid

REGISTRATION = [
    "PHerc1667/transforms/" + s + "-r2/fit/transform.json"
    for s in ("20251217075048-to-20231117161658", "20260323082859-to-20251217075048")
]
SCANS = [
    "PHerc1667/volumes/" + s + "-masked.zarr/0/"
    for s in ("20251217075048-2.399um-0.2m-78keV", "20260323082859-1.129um-0.2m-59keV")
]
BATCH = 8192


class FixedToMoving:
    """Apply the inverse affine plus the published inverse residual, in float64."""

    def __init__(self, record):
        d = record["deformation"]
        if (
            record["schema_version"] != "1.3.0"
            or d["kernel"] != "-r"
            or d["model"] != "thin-plate-spline"
        ):
            raise Mismatch("Unrecognized deformation model")
        inv = d["inverse"]
        self.centre = np.asarray(inv["centre"], float)
        self.scale = float(inv["scale"])
        self.control = np.asarray(inv["control_points"], float)
        self.weight = np.asarray(inv["weights"], float)
        self.poly = np.asarray(inv["affine"], float)
        m = np.asarray(record["transformation_matrix"], float)
        if (
            m.shape != (3, 4)
            or self.centre.shape != (3,)
            or self.scale <= 0
            or self.control.ndim != 2
            or self.control.shape[1] != 3
            or len(self.control) < 4
            or len(self.control) > 2048
            or self.control.shape != self.weight.shape
            or self.poly.shape != (4, 3)
            or not all(
                np.isfinite(a).all()
                for a in (
                    self.scale,
                    self.centre,
                    m,
                    self.control,
                    self.weight,
                    self.poly,
                )
            )
        ):
            raise Mismatch("Non-finite or ill-shaped transform")
        if np.linalg.cond(m[:, :3]) > 1e5:
            raise Mismatch("Ill-conditioned transform")
        self.shift = m[:, 3]
        self.linear = np.linalg.inv(m[:, :3]).T

    def __call__(self, xyz):
        points = np.asarray(xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise Mismatch("Expected finite N by 3 input")
        result = np.empty_like(points)
        for i in range(0, len(points), BATCH):
            pts = points[i : i + BATCH]
            base = (pts - self.shift) @ self.linear
            correction = self.poly[0] + (pts - self.centre) @ (
                self.poly[1:] / self.scale
            )
            result[i : i + BATCH] = (
                base
                + correction
                - cdist(pts, self.control) @ (self.weight / self.scale)
            )
        if not np.isfinite(result).all():
            raise Mismatch("Non-finite transformed coordinate")
        return result


def chain(xyz, maps):
    pts = np.asarray(xyz, float)
    for transform in maps:
        pts = transform(pts)
    return pts


def inside(xyz, shape_zyx):
    """Test the coordinates actually written, using the target Zarr bounds."""
    shape = np.asarray(shape_zyx, float)
    if shape.shape != (3,) or not np.isfinite(shape).all() or np.any(shape < 2):
        raise Mismatch("Bad scan dimensions")
    return np.all((xyz >= 0) & (xyz <= shape[::-1] - 1), axis=1)


def register(norm, fixed, target, maps, shape_zyx, controls=None):
    """Reproduce *all* known XYZs first. Write only missing and in-bounds candidates."""
    if not maps:
        raise Mismatch("No transform")
    for a in (norm, fixed, target):
        check_mesh(a)
    if not (norm.shape == fixed.shape == target.shape):
        raise Mismatch("Unexpected dimensions")
    vn = valid(norm)
    if not np.array_equal(valid(target), vn):
        raise Mismatch("Different support")
    if not np.array_equal(norm[vn].view("u4"), fixed[vn].view("u4")):
        raise Mismatch("Changed input support")
    known = np.flatnonzero(vn)
    if not len(known):
        raise Mismatch("No checks available")
    worst = 0.0
    before = norm.reshape(-1, 3)
    release = target.reshape(-1, 3)
    for i in range(0, len(known), BATCH):
        ids = known[i : i + BATCH]
        predicted = chain(before[ids], maps).astype("f4")
        delta = np.linalg.norm(predicted.astype(float) - release[ids], axis=1)
        if not np.isfinite(delta).all() or delta.max() > 1e-5:
            raise Mismatch("Replayed xyz disagreement exceeds 0.00001 target voxel")
        worst = max(worst, float(delta.max()))
    wanted = valid(fixed) & ~vn
    pts = chain(fixed[wanted], maps).astype("f4")
    if not np.isfinite(pts).all() or np.any(pts == -1):
        raise Mismatch("Invalid projected point")
    use = inside(pts, shape_zyx)
    edited = np.zeros_like(vn)
    edited[wanted] = use
    out = target.copy()
    out[edited] = pts[use]
    if not np.array_equal(out[~edited].view("u4"), target[~edited].view("u4")):
        raise Mismatch("Unintended change")
    audit = {
        "verified_vertices": len(known),
        "max_error_after_rounding": worst,
        "shape_zyx": list(shape_zyx),
        "mask_mismatches": 0,
        "missing_at_candidate": len(pts),
        "restored": int(use.sum()),
        "outside_scan_skipped": int((~use).sum()),
        "retained_unchanged": True,
    }
    if controls is not None:
        indices, source = controls
        if not vn[indices].all():
            raise Mismatch("Bad holdout")
        pred = chain(source, maps).astype("f4")
        audit["hidden_controls"] = len(pred)
        audit["hidden_error"] = metrics(
            np.linalg.norm(pred.astype(float) - target[indices], axis=1)
        )
    return out, edited, audit
