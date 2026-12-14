import json
from pathlib import Path

import imagecodecs
import numpy as np
import pytest
from seamcheck.grid import sample4

from addendum.projection import (
    CORE,
    DX,
    errors,
    geometry_patch,
    held_out_patches,
    image_row,
    maximum_score,
    mesh_axis,
    score_stats,
    unit,
)


def test_image_index_and_slack():
    buf = bytearray()
    blocks = []
    for i in range(23):
        part = imagecodecs.zstd_encode(np.full((128, 2048), i + 1, dtype=np.uint8))
        blocks.append((len(buf), len(part)))
        buf.extend(part)
        buf.extend(b"\0" * 13)
    idx = np.array(blocks, dtype="<u8")
    view = image_row(bytes(buf) + idx.tobytes())
    assert view.shape == (128, 46340)
    assert view[0, 0] == 1 and view[-1, -1] == 23 and view[12, 2048] == 2
    for invalid in [
        b"",
        bytes(buf) + np.zeros_like(idx).tobytes(),
        bytes(buf) + np.full_like(idx, 2**64 - 1).tobytes(),
    ]:
        with pytest.raises(ValueError):
            image_row(invalid)


def test_level2_origin_and_bilinear():
    j = np.array([0, 12, 123, 128, 4095, 4096, 44512])
    for size in (128, 2048):
        np.testing.assert_allclose(
            mesh_axis(j, size), (j + 0.5) / 5, atol=0.0013, rtol=0
        )
    y, x = np.indices((16, 20))
    p = 4 * np.stack([x + 4, y + 8, 5 + x * 2 + y], -1).astype("f4")
    xs, ys = np.arange(12, 82), np.arange(10, 63)
    a, n = geometry_patch(p, (0, 0), ys, xs)
    y, x = np.meshgrid((ys + 0.5) / 5, (xs + 0.5) / 5, indexing="ij")
    np.testing.assert_allclose(
        a, np.stack([x + 4, y + 8, 5 + x * 2 + y], -1), atol=1e-5
    )
    assert np.max(np.abs(n - np.array([-2, -1, 1]) / np.sqrt(6))) < 2e-7
    with pytest.raises(ValueError, match="stencil"):
        geometry_patch(p, (0, 0), ys, np.array([0]))
    p[0, 0, :] = -1
    with pytest.raises(ValueError, match="complete"):
        geometry_patch(p, (0, 0), ys, xs)
    with pytest.raises(ValueError):
        unit(np.zeros((6, 3), dtype="f4"))


def test_xyz_chunk_crossing():
    # Intensity is a function of x and z. An asymmetric test detects axis swaps.
    seen = set()

    def read(index):
        seen.add(index)
        z, y, x = index
        assert x in (0, 1) and y == 2 and z == 3
        return np.broadcast_to(
            (np.arange(256, dtype="u1") // 4 + x * 100)[None, None, :], (256,) * 3
        )

    p = np.array([[[254.4, 600.0, 900.0], [249.6, 600.0, 900.0]]], dtype="f4")
    n = np.zeros_like(p)
    n[..., 0] = 1
    a = maximum_score(p, n, read)
    np.testing.assert_array_equal(a, [[100, 63]])
    np.testing.assert_array_equal(a, maximum_score(p, -n, read))
    assert seen == {(3, 2, 0), (3, 2, 1)}
    with pytest.raises(ValueError, match="volume"):
        maximum_score(p * 0, n, read)


def test_projection_mask_geometry():
    assert DX[CORE].tolist() == list(range(-8, 42))
    assert len(DX) == 256
    for offset in (-100, 100):
        assert set(DX[CORE] + offset) <= set(DX[~CORE])
    a = np.array([[0, 3], [0, 128]], dtype="u1")
    b = np.array([[255, 2], [0, 128]], dtype="u1")
    assert errors(a, b)["absolute_error_sum"] == 256
    assert score_stats(a)["at_least_128"] == 1


def test_control_has_no_native_target_leak():
    y, x = np.indices((11, 23))
    grid = np.stack([x, y, x * x], axis=2).astype("f4")
    r, c = np.indices((44, 92))
    raw = sample4(grid, r, c).astype("f4")
    t = 4 * 10 - 2
    selected = np.zeros((11, 23), dtype=bool)
    selected[:, 10] = True
    a, b, _ = held_out_patches(raw, t, 4, 36, grid, selected)
    assert not np.array_equal(a, b)
    raw[:, t : t + 8] += 500
    p, q, _ = held_out_patches(raw, t, 4, 36, grid, selected)
    np.testing.assert_array_equal(p, a)
    np.testing.assert_array_equal(q, b)
    with pytest.raises(ValueError, match="support"):
        held_out_patches(raw, t, 4, 36, grid, ~selected)


def test_reference_panel_totals():
    folder = Path(__file__).resolve().parents[1] / "results"
    r = json.loads((folder / "projection.json").read_text())
    g = json.loads((folder / "metrics.json").read_text())
    c = r["controls"]
    assert r["after"]["pixels"] == r["before"]["pixels"] == 43 * 128 * 50
    assert r["flanks"]["pixels"] == 43 * 128 * (256 - 50)
    assert len(r["by_column"]) == r["columns"] == 43
    assert (
        sum(m["after"]["at_least_128"] for m in r["by_column"])
        == r["after"]["at_least_128"]
    )
    assert all(
        r["input_sha256"][k] == v
        for k, v in g["input_sha256"].items()
        if "20260623143441-" in k
    )
    assert len({s["column"] for s in c["by_window"]}) == 82
    for h in g["holdouts"]:
        a = {row["column"] for row in h["by_column"]}
        b = {row["column"] for row in c["by_window"] if row["offset"] == h["offset"]}
        assert a == b
    assert (
        sum(m["source"]["mae"] < m["chord"]["mae"] for m in c["by_window"])
        == c["lower_mae"]
    )


def test_one_missing_bilinear_parent():
    y, x = np.indices((11, 23))
    grid = np.stack([x, y, x * x], axis=2).astype("f4")
    raw = sample4(grid, *np.indices((44, 92))).astype("f4")
    selected = np.ones((11, 23), dtype=bool)
    selected[4, 10] = False
    with pytest.raises(ValueError, match="support"):
        held_out_patches(raw, 38, 4, 36, grid, selected)
