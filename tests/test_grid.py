import numpy as np
import pytest

from seamcheck.grid import (
    Mismatch,
    expand_mask,
    holdout,
    load_grid,
    repair,
    sample4,
    select,
    transfer4,
    valid,
)
from seamcheck.study import save_copy


def sample():
    y, x = np.mgrid[0:60, 0:107]
    source = np.stack((3 * x + 100, 4 * y + 11, x * x / 5 + y), axis=-1).astype("f4")
    original = source[4:54, 1:101][::-1, ::-1].copy()
    original[28, 36] = source[25, 64] = -1
    broken = original.copy()
    broken[5:45, [9, 23, 65]] = -1
    return source, original, broken


def test_detect_and_preserve():
    source, original, broken = sample()
    broken[2, 41:47] = -1
    broken[0:18, 0] = -1
    pre = broken.copy()
    fixed, edits, a = repair(broken, source)
    assert a["source_rc"] == [[-1, 53], [-1, 100]]
    assert a["columns"] == [9, 23, 65] and a["restored"] == 120
    np.testing.assert_array_equal(pre, broken)
    np.testing.assert_array_equal(fixed[edits], original[edits])
    assert np.all(fixed[0:18, 0] == -1) and np.all(fixed[2, 41:47] == -1)
    assert np.all(fixed[28, 36] == -1)
    np.testing.assert_array_equal(fixed[~edits].view("u4"), pre[~edits].view("u4"))


def test_holdout():
    source, _, broken = sample()
    stats = holdout(broken, source, [9, 23, 65])
    assert stats["hidden"] == stats["recovered"] == 150
    assert stats["source_copy_error"]["max"] == 0
    assert stats["linear_midpoint_error"]["median"] > 0.1


def test_single_and_wide_holes():
    _, original, _ = sample()
    original[:, 55:57] = -1
    original[:, 0] = -1
    original[:, 66] = -1
    gaps, cols = select(valid(original))
    assert list(cols) == [66] and gaps.sum() == 50


@pytest.mark.parametrize(
    "mode",
    [
        "partial",
        "nan",
        "inf",
        "offset",
        "badref",
        "notobserved",
        "unrelated",
        "transposed",
        "noholes",
        "badshape",
        "largeerror",
    ],
)
def test_veto(mode):
    s, o, b = sample()
    if mode == "partial":
        b[10, 9, 0] = 1
    if mode == "nan":
        s[0, 0, 0] = np.nan
    if mode == "inf":
        b[3, 2, 1] = np.inf
    if mode == "offset":
        s[s != -1] += 0.1
    if mode == "badref":
        s[53 - 20, 100 - 9] = -1
    if mode == "notobserved":
        s[53 - 20, 100 - 10] = -1
    if mode == "unrelated":
        s[:] = 7
    if mode == "transposed":
        s = s.swapaxes(0, 1)
    if mode == "noholes":
        b = o
    if mode == "badshape":
        s = s[:1]
    if mode == "largeerror":
        b[1, 1, 0] += 0.1
    with pytest.raises(Mismatch):
        repair(b, s)


def test_transfer(tmp_path):
    s, o, b = sample()
    fixed, mask, _ = repair(b, s)
    release = np.full((200, 400, 3), -1, "f4")
    r, c = np.where(expand_mask(valid(b)))
    release[r, c] = sample4(b, r, c)
    high, gain, a = transfer4(b, fixed, release)
    assert a["retained_unchanged"]
    assert a["restored"] > int(mask.sum()) * 16
    assert np.array_equal(valid(high), expand_mask(valid(o)))
    assert np.array_equal(high[~gain].view("u4"), release[~gain].view("u4"))
    save_copy(tmp_path / "new", high, gain)
    assert np.array_equal(load_grid(tmp_path / "new"), high)
    with pytest.raises(FileExistsError):
        save_copy(tmp_path / "new", high, gain)
    release[0, 0, 2] += 0.1
    with pytest.raises(Mismatch):
        transfer4(b, fixed, release)
    release[0, 0] = -1
    with pytest.raises(Mismatch):
        transfer4(b, fixed, release)
    release[0, 0] = np.nan
    with pytest.raises(Mismatch):
        transfer4(b, fixed, release)


def test_edge_transfer():
    v = np.full((4, 5), True)
    assert expand_mask(v).all()
    v[0, 0] = False
    assert np.sum(~expand_mask(v)) == 36
    with pytest.raises(ValueError):
        expand_mask(v, 3)
