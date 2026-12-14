"""Offline regressions for the diagnostic. No scan or network access."""

import numpy as np
import pytest

from seamcheck.fingerprint import FACES, _lookup, replay, shape_risk


def test_known_edge_is_lost_when_contracted():
    # 0-based x=1168. The incident squares give one exact zero in
    # split-product arithmetic. The contracted path makes it negative.
    shape = (594, 2317)
    count = []
    for fused in (False, True):
        hits, rows, cols = _lookup(shape, (-1, -1), fused)
        y, x = 97, 1168
        count.append(
            sum(bool(hits[k, rows[y - k // 2], cols[x - k % 2]]) for k in range(4))
        )
    assert count == [1, 0]
    assert shape_risk(shape) == 21930
    assert shape_risk((628, 9204)) == 22140


@pytest.mark.parametrize("signs", list(FACES))
def test_shape_risk_agrees_with_full_count(signs):
    for h, w in [(2, 2), (17, 33), (67, 257), (31, 2317), (2317, 29)]:
        mask = np.ones((h, w), dtype=bool)
        out = replay(mask, signs)
        assert shape_risk((h, w), signs) == int((~out[1:-1, 1:-1]).sum())
        assert mask.all()


def test_shape_alone_is_insufficient():
    # A grid-aligned dyadic rectangle with one missing corner lacks a
    # complete quad. With all four corners present, all four are covered.
    m = np.ones((2, 2), bool)
    assert replay(m).all()
    m[0, 0] = False
    assert not replay(m).any()
    assert shape_risk(m.shape) == 0


@pytest.mark.parametrize("shape", [(1, 15), (15, 0), (5, 2**20 + 1)])
def test_shape_guard(shape):
    with pytest.raises(ValueError):
        shape_risk(shape)


def test_coverage_is_monotone_and_never_fabricates_parent_support():
    rng = np.random.default_rng(782)
    all_vertices = np.ones((51, 2317), bool)
    fewer = rng.uniform(size=all_vertices.shape) > 0.19
    original = fewer.copy()
    for signs in FACES:
        for mode in (False, True):
            covered = replay(fewer, signs, mode)
            assert not (covered & ~fewer).any()
            assert not (covered & ~replay(all_vertices, signs, mode)).any()
    assert np.array_equal(fewer, original)


def test_identification_needs_full_agreement_even_for_one_extra_missing_cell():
    from seamcheck.fingerprint import inspect
    from seamcheck.grid import Mismatch

    j, i = np.meshgrid(np.arange(2317), np.arange(33))
    src = np.stack([j, i, i * 10 + j], axis=-1).astype("f")
    flat = src[::-1, ::-1].copy()
    norm = src.copy()
    modeled = replay(np.ones(j.shape, bool))
    norm[~modeled] = -1
    assert inspect(norm, flat)["exact_matches"] == ["contract_first_product"]
    norm[9, 12] = -1
    report = inspect(norm, flat)
    assert report["exact_matches"] == []
    assert report["mismatched_mask_bits"]["contract_first_product"] == 1
    norm[10, 13, 1] += 0.10
    with pytest.raises(Mismatch):
        inspect(norm, flat)


def test_reference_rectangle_can_be_ambiguous():
    from seamcheck.fingerprint import inspect

    j, i = np.meshgrid(np.arange(33), np.arange(17))
    small = np.stack([j, i, i * 3 + j], axis=-1).astype("f")
    result = inspect(small, small)
    assert len(result["exact_matches"]) == 3
    assert result["source_only"] == 0


def test_double_rounding_around_binary32_midpoint():
    from seamcheck.fingerprint import _contract

    f = np.float32
    a = f(1.5)
    b = np.nextafter(f(1), f(2))
    small = f(2**-60)
    # A binary64 subtraction hides this change. Round once at binary32
    # precision and it breaks the tie toward the smaller representable value.
    double = f(float(a) * float(b) - float(small))
    assert _contract(a, b, small, f(1)) == np.nextafter(double, f(0))
    assert _contract(-a, b, -small, f(1)) == np.nextafter(-double, f(0))
    assert _contract(a, b, f(0), f(1)) == double


def test_shape_screen_does_not_exclude_boundary_losses():
    mask = np.zeros((8, 22), bool)
    mask[1:-1, 2:-2] = True
    assert shape_risk(mask.shape) == 0
    assert int((mask & ~replay(mask)).sum()) == 1


def test_screen_uses_all_four_orders():
    from seamcheck.fingerprint import screen

    cases = list(
        screen([{"height": "594", "width": "2317"}, {"height": "33", "width": "33"}])
    )
    assert len(cases) == 1
    assert cases[0][1] == {
        "unflipped": 22016,
        "both_axes_flipped": 21930,
        "rows_flipped": 21930,
        "columns_flipped": 22016,
    }
