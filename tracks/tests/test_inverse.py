import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from tracks.inverse import (
    children,
    displacement_bounds,
    group_bounds,
    locate,
    quad,
    subcorners,
    witnesses,
)
from tracks.replay import bridge, line_stats, pinned, project, support


def plane(h=8, w=16):
    r, c = np.mgrid[0:h, 0:w]
    return np.stack((c * 20.0, r * 20.0, 500 + r - c + 0.2 * r * c), axis=2)


def test_split_child_vertices():
    z = plane(2, 2)
    v = children(z.reshape(1, 4, 3))
    actual = np.array(list(np.ndindex(3, 3)), float) * 0.5
    expected = np.stack(
        [map_coordinates(f, actual.T, order=1) for f in z.transpose(2, 0, 1)], axis=1
    )
    assert np.allclose(
        v,
        quad(expected.reshape(3, 3, 3), np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])),
    )


def test_grid_edges_have_complete_coverage():
    a = plane(8, 12)
    v = np.ones(a.shape[:2], bool)
    uv = np.array([[0, 0], [1, 1], [2.0, 3.0], [3.89, 3.998], [6.99, 10.93], [7, 11]])
    targets = np.stack(
        [map_coordinates(p, uv.T, order=1) for p in a.transpose(2, 0, 1)], axis=1
    )
    targets = 4 * np.round(targets / 4, 3)
    ls = locate(a, v, targets, tile=3)
    inside = np.all(
        (ls.cell + ls.offsets <= uv[ls.owner])
        & (ls.cell + ls.offsets + ls.width >= uv[ls.owner]),
        axis=1,
    )
    assert len(np.unique(ls.owner[inside])) == len(targets)
    xy, z = witnesses(ls, targets)
    assert np.array_equal(np.round(z / 4, 3), targets / 4)
    assert np.max(abs(project(a, xy) - z)) < 1e-8


def test_every_matching_winding_is_retained():
    block = plane(4, 4)
    grid = np.concatenate((block, block), axis=0)
    valid = np.ones(grid.shape[:2], bool)
    uv = np.array([[1.112, 1.94]])
    pts = project(grid, uv)
    ls = locate(grid, valid, pts, tile=2)
    lo, hi = group_bounds(
        ls.owner, ls.cell + ls.offsets, ls.cell + ls.offsets + ls.width, 1
    )
    assert hi[0, 0] - lo[0, 0] >= 4.0
    valid[1, 1] = False
    with pytest.raises(ValueError, match="Ambiguous"):
        support(valid, ls, 1)


def test_unmatched():
    g = plane(4, 5)
    t = np.array([[10.0, 80.0, 600.0]])
    ls = locate(g, np.ones(g.shape[:2], bool), t)
    assert not len(ls.owner)
    with pytest.raises(ValueError, match="forward witness"):
        witnesses(ls, t)
    with pytest.raises(ValueError, match="Unmatched"):
        support(np.ones(g.shape[:2], bool), ls, 1)


@pytest.mark.parametrize("field", ["upper", "lower"])
def test_bounds_conservative_on_curved_grid(field):
    g = plane(15, 22)
    uv = np.random.default_rng(4).uniform([0.001, 0.001], [13.99, 20.99], size=(123, 2))
    targets = 4 * np.round(project(g, uv) / 4, 3)
    valid = np.ones(g.shape[:2], bool)
    ls = locate(g, valid, targets, tile=5)
    new = g + np.random.default_rng(2).normal(0, 2, g.shape)
    assert subcorners(new, ls).shape == ls.corners.shape
    low, high = displacement_bounds(g, new, ls, len(uv))
    distance = np.linalg.norm(project(g, uv) - project(new, uv), axis=1)
    if field == "upper":
        assert np.all(high >= distance)
    else:
        assert np.all(low <= distance)


def test_bad_params():
    g = plane()
    v = np.ones(g.shape[:2], bool)
    for arg in [{"half": 0}, {"depth": 22}, {"tile": 0}]:
        with pytest.raises(ValueError):
            locate(g, v, g[0], **arg)
    with pytest.raises(ValueError):
        locate(g, v, np.full((1, 3), np.nan))


def test_bias_guard_on_tail():
    g = plane()
    v = np.ones(g.shape[:2], bool)
    with pytest.raises(ValueError, match="Too many"):
        locate(g, v, g[0], limit=1)


def test_tiny_bridge():
    g = plane(5, 21)
    g[:, :, 2] = 4.0
    expected = g.copy()
    g[0, :3] = g[1, 4:14] = g[2, 4:15] = g[3, -4:] = g[4, 5:9] = -1
    g[4, 9, 0] += 15.0
    old = g.copy()
    a, added, s = bridge(g)
    assert s == 20.0
    assert added.sum() == 10 and added[1, 4:14].all()
    assert np.array_equal(g, old) and np.allclose(a[added], expected[added])
    assert np.array_equal(a[~added], g[~added])


def test_bridge_accepts_either_side_at_threshold():
    g = plane(3, 17)
    g[:, :, 2] = 5
    g[1, 2:6] = g[2, 2:6] = -1
    # +/-9.99%, both just inside the limit.
    g[1, 6, 0] += 9.99
    g[2, 6, 0] -= 9.99
    _, mask, _ = bridge(g)
    assert mask.sum() == 8


def test_bridge_fails_no_reference():
    with pytest.raises(ValueError, match="reference"):
        bridge(np.full((2, 11, 3), -1.0))


def test_lengths():
    p = np.ones(30, bool)
    p[[0, 17]] = False
    lines = [{"xray_pairs": 1, "xray_agree": 1, "name": x} for x in ("a", "b", "c")]
    total, rows = line_stats([slice(0, 10), slice(10, 20), slice(20, 30)], lines, p)
    assert total["affected"] == 2 and total["internal"] == 1
    assert total["original_fixed_sample_parts_ge6"] == 3
    assert total["original_fixed_samples_in_parts_ge6"] == 26
    assert rows[1]["in_parts_ge6"] == 7


def test_reject_cache_corruption(tmp_path):
    from tracks.replay import FILES

    (tmp_path / FILES["constraints"][0]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unrecognized"):
        pinned(tmp_path, "constraints")
