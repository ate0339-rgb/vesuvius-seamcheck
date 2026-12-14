import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from seamcheck.grid import expand_mask, sample4, valid

from addendum.validate import (
    boundary_near,
    closest,
    compare,
    complete,
    hidden_trial,
    interior8,
    paired_queries,
    run_spacing,
    summary,
    write_details,
)


@pytest.fixture(scope="session")
def exe(tmp_path_factory):
    path = tmp_path_factory.mktemp("compiled") / "closest"
    cc = shutil.which("c++")
    if not cc:
        pytest.fail("A C++17 compiler is required for the independent geometry tests")
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-O2",
            str(Path(__file__).parents[1] / "closest.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


def plane(h, w):
    y, x = np.indices((h, w))
    return np.stack([x, y, x * 0], axis=2).astype("f4")


def test_gap_counts():
    v = np.ones((8, 60), dtype=bool)
    for row, n in enumerate((8, 7, 8, 9, 16, 8, 7, 9)):
        v[row, 10 : 10 + n] = False
    v[3, :8] = False
    v[4, -8:] = False
    v[5, 29:37] = False
    y, x = interior8(v)
    assert y.tolist() == [0, 2, 5, 5] and x.tolist() == [10, 10, 10, 29]


@pytest.mark.parametrize("c", [2, 5, 7, 10, 15])
def test_pixel_alignment(c):
    v = np.ones((10, 18), dtype=bool)
    v[:, c] = False
    assert np.array_equal(
        np.where(~expand_mask(v)[0])[0], np.arange(4 * c - 2, 4 * c + 6)
    )


def test_complete_and_partial():
    a = plane(15, 45)
    mask = np.zeros(a.shape[:2], dtype=bool)
    mask[:, 7:15] = True
    mask[0, 27:31] = True
    b = a.copy()
    b[mask] = -1
    info = run_spacing(b, a, mask)
    assert info["before"]["runs"] == info["complete_runs"] == 15
    assert info["other_repaired_points"] == 4 and info["after"]["runs"] == 0
    assert info["path_ratio"]["min"] == info["path_ratio"]["max"] == 1
    assert info["outside_ten_percent"] == 0
    q, m, r, s = paired_queries(b, a, mask)
    np.testing.assert_array_equal(q[m], q[len(a[mask]) + 30 :].reshape(-1, 8, 3))
    np.testing.assert_array_equal(s, np.repeat(7, 15))
    np.testing.assert_array_equal(r, np.arange(15))
    # Distort one recovered point. It should be flagged, not removed.
    a[5, 10, 2] += 5
    v = run_spacing(b, a, mask)
    assert v["outside_ten_percent"] == 1 and v["flagged"][0]["row"] == 5


def test_boundary_cases():
    v = plane(8, 9)
    near, q = boundary_near(v, np.array([0, 2 * 9 + 3]))
    assert q == 56 and near.tolist() == [True, False]
    v[4, 4] = -1
    assert complete(valid(v)).sum() == 52
    assert boundary_near(v, np.array([2 * 9 + 3]))[0].tolist() == [True]


def test_holdout_before_calibration():
    n = plane(36, 109)
    n[..., 2] = 0.75 * n[..., 0] ** 2
    n[:, [11, 32, 60, 89]] = -1
    parent = plane(36, 109)
    parent[..., 2] = 0.75 * parent[..., 0] ** 2
    y, x = np.where(expand_mask(valid(n)))
    raw = np.full((144, 436, 3), -1, dtype="f4")
    raw[y, x] = sample4(n, y, x)
    a = hidden_trial(n, parent, raw, [11, 32, 60, 89], 5)
    assert a["source"]["max"] == 0 and a["chord"]["median"] > 0
    assert a["align_vertices"] == 36 * (109 - 8)
    assert a["tested_points"] == 144 * 4 * 8
    assert a["columns_better_p95"] == 4
    # Changing only the hidden high-res truth must affect error, not predictions.
    mid = 4 * (11 + 5) - 2
    raw[:, mid : mid + 8, 2] += 30
    b = hidden_trial(n, parent, raw, [11, 32, 60, 89], 5)
    assert b["source"]["max"] == 30 and b["source"]["p95"] == 30
    with pytest.raises(ValueError):
        hidden_trial(n, parent, raw, [11, 32, 60, 89], 1)


def test_analytic_distances(exe):
    s = plane(17, 24)
    q = np.array([[0.25, 0.5, 3.0], [-2, 0, 0], [30, 20, 0], [23, 16, 0]], dtype="f4")
    for flip in (True, False):
        d, _ = closest(exe, s, q, flip)
        np.testing.assert_allclose(d, [3, 2, np.sqrt(65), 0], rtol=0, atol=1e-10)
    # A missing column separates the sheet. It must never be bridged.
    s[:, 7] = -1
    d, _ = closest(exe, s, np.array([[7.0, 4.0, 0.0]], dtype="f4"))
    np.testing.assert_allclose(d, [1])
    s[:] = 0
    np.testing.assert_allclose(
        closest(exe, s, q)[0], np.linalg.norm(q.astype(float), axis=1)
    )


def test_query_validation(exe):
    a = plane(10, 16)
    for q in ([-1, 0, 1], [np.inf, 1, 1], [np.nan, 1, 1]):
        with pytest.raises(ValueError):
            closest(exe, a, np.array([q]))
    for bad in (np.array([]), np.array([1.0, np.nan])):
        with pytest.raises(ValueError):
            summary(bad)
    with pytest.raises(subprocess.CalledProcessError):
        closest(exe, np.full_like(a, -1), np.ones((1, 3), dtype="f4"))


def all_triangles(s, flip):
    y, x = np.where(complete(valid(s)))
    p = s[y, x]
    q = s[y + 1, x]
    r = s[y, x + 1]
    t = s[y + 1, x + 1]
    f = [(p, q, r), (t, q, r)] if flip else [(p, q, t), (p, r, t)]
    return np.vstack([np.stack(v, axis=1) for v in f]).astype("f8")


def brute_distance(point, triangles):
    # Independent vectorized enumeration of every face, including every edge.
    # Project to the plane, test side signs in the plane and clamp edge projections.
    point = np.asarray(point, dtype="f8")
    a, b, c = triangles.transpose(1, 0, 2)
    raw = np.cross(b - a, c - a)
    norm = np.linalg.norm(raw, axis=1)
    safe = norm > 1e-12
    unit = raw / np.where(safe, norm, 1)[:, None]
    perpendicular = np.sum((point - a) * unit, axis=1)
    p = point - unit * perpendicular[:, None]
    best = np.inf
    for start, end in ((a, b), (b, c), (c, a)):
        v = end - start
        safe &= np.sum(np.cross(v, p - start) * unit, axis=1) >= 0
        den = np.sum(v * v, axis=1)
        t = np.clip(
            np.sum((point - start) * v, axis=1) / np.where(den > 0, den, 1), 0, 1
        )
        best = min(best, np.linalg.norm(start + t[:, None] * v - point, axis=1).min())
    distances = np.abs(perpendicular[safe])
    return min(best, distances.min(initial=np.inf))


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("seed", [2, 79, 2026])
def test_bvh_against_all_triangles(exe, flip, seed):
    rng = np.random.default_rng(seed)
    s = plane(16, 19)
    s[..., 0] = np.sin(0.32 * s[..., 0]) * 9
    s += rng.normal(0, 0.8, s.shape).astype("f4")
    s[rng.random(s.shape[:2]) < 0.08] = -1
    s[10:13, 9:12] = s[9, 7]
    queries = rng.uniform([-10, -4, -5], [12, 22, 6], (17, 3)).astype("f4")
    d, idx = closest(exe, s, queries, flip)
    tri = all_triangles(s, flip)
    slow = [brute_distance(p, tri) for p in queries]
    np.testing.assert_allclose(d, slow, rtol=1e-10, atol=2e-11)
    for p, matched, k in zip(queries, d, idx, strict=True):
        y, x = divmod(k, s.shape[1])
        actual = brute_distance(p, all_triangles(s[y : y + 2, x : x + 2], flip))
        assert abs(matched - actual) < 1e-10


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        np.array([9999999, 1, 51, 0], dtype="=u8").tobytes(),
        np.array([9, 9, 1, 3], dtype="=u8").tobytes(),
    ],
)
def test_bad_input_is_rejected(exe, bad):
    proc = subprocess.run([str(exe)], input=bad, capture_output=True, check=False)
    assert proc.returncode == 1 and not proc.stdout


def test_partial_runs_and_local_report(exe, tmp_path):
    import csv

    a = plane(15, 71)
    m = np.zeros(a.shape[:2], dtype=bool)
    m[:, 2:10] = True
    m[:, 14:22] = True
    m[:, 40:48] = True
    b = a.copy()
    b[m] = -1
    detail = {}
    stats = run_spacing(b, a, m, detail=detail)
    assert stats["complete_runs"] == 45
    assert stats["complete_runs_without_full_context"] == 30
    score, d, flags = compare(b, a, m, a, exe, False, detail=detail)
    assert np.all(d == 0) and not flags and score["runs_equal"] == 45
    path = tmp_path / "runs.csv"
    write_details(path, detail)
    with path.open() as fp:
        lines = list(csv.DictReader(fp))
    assert len(lines) == 45
    assert [r["path_ratio"] for r in lines[:3]] == ["", "", "1.0"]
    assert [r["start"] for r in lines[:3]] == ["2", "14", "40"]
    assert all(float(r["source_max"]) == 0 for r in lines)
    detail["row"][0] += 1
    with pytest.raises(ValueError, match="align"):
        compare(b, a, m, a, exe, False, detail=detail)


def test_old_and_new_eight_wide():
    a = plane(30, 65)
    m = np.zeros(a.shape[:2], dtype=bool)
    m[:, 13:21] = True
    # One earlier eight-wide gap and a twelve-wide gap reduced to eight.
    a[0, 28:36] = -1
    a[1, 38:46] = -1
    m[1, 34:38] = True
    b = a.copy()
    b[m] = -1
    v = run_spacing(b, a, m)
    assert v["before"]["runs"] == 31 and v["after"]["runs"] == 2
    assert v["after"]["same_start_and_width"] == 1
    assert v["after"]["newly_eight_wide"] == 1
    assert v["after"]["recurring"] == 0


def test_invalid_surface(exe):
    a = plane(5, 5)
    with pytest.raises(ValueError, match="query points"):
        closest(exe, a, np.empty((0, 3), dtype="f4"))
    a[2, 3, 1] = -1
    with pytest.raises(ValueError, match="sentinel"):
        closest(exe, a, np.ones((1, 3), dtype="f4"))


def test_reference_comparison():
    from addendum.check import compare as compare_reports

    ref = {"numbers": [42, 8.0], "unchanged": True, "hash": "abc"}
    compare_reports(ref, {**ref, "numbers": [42, 8.000000001]})
    for bad in (
        {"numbers": [42, 9.0]},
        {"numbers": [42.0, 8.0]},
        {"unchanged": 1},
        {"hash": "def"},
        {"extra": False},
        {"numbers": [42, np.nan]},
        {"numbers": [42]},
    ):
        with pytest.raises(ValueError):
            compare_reports(ref, {**ref, **bad})


def test_archived_summary():
    import json

    from addendum.check import REFERENCE

    s = json.loads(REFERENCE.read_text())
    assert len(s["input_sha256"]) == 12
    a, b = s["july_main"], s["july_other"]
    gap, june = s["spacing"], s["june"]
    assert june["verified_vertices"] + june["restored"] == june["after"]
    assert june["restored"] == gap["complete_runs"] * 8 + gap["other_repaired_points"]
    assert (
        gap["after"]["runs"]
        == gap["after"]["same_start_and_width"] + gap["after"]["newly_eight_wide"]
    )
    assert (
        gap["path_ratio"]["n"] + gap["complete_runs_without_full_context"]
        == gap["complete_runs"]
    )
    for panel in (a, b):
        assert panel["all_repaired"]["n"] == june["restored"]
        assert panel["paired_runs"] * 2 == panel["untouched_endpoints"]["n"]
        assert sum(t["runs"] for t in panel["by_start"]) == gap["complete_runs"]
        assert (
            panel["paired_runs"] * 8
            == panel["chord_in_runs"]["n"]
            == gap["full_run_points"]
        )
    for h in s["holdouts"]:
        assert sum(r["runs"] for r in h["by_column"]) == h["tested_runs"]
        assert h["source_unpaired"]["n"] == h["outside_paired_test"]
        assert h["tested_points"] + h["outside_paired_test"] == h["withheld_native"]
        assert h["tested_points"] == sum(p["source"]["n"] for p in h["by_position"])
