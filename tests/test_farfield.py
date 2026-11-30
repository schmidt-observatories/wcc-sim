"""Nested-grid far field (wcc_sim.farfield) against the exact profile."""

import numpy as np
import pytest

from wcc_sim.farfield import HALF, R0, _upsample2, far_field, level_weight, top_level


def test_rings_sum_to_one():
    r = np.geomspace(1.0, 40000.0, 400)
    top = top_level(40000.0)
    total = sum(level_weight(r, j, top=(j == top)) for j in range(top + 1))
    assert np.allclose(total, 1.0)
    assert np.all(level_weight(r[r <= R0], 0) == 1.0)
    assert np.all(level_weight(r[r >= 2 * R0], 0) < 1e-12)       # ring 0 ends at 128 px
    assert HALF == 2 * R0


def test_upsample_is_exact_for_a_plane():
    y, x = np.mgrid[-2:8, -2:11].astype(float)                    # cells -2 .. with margin
    fine = _upsample2(3.0 + 0.5 * x - 0.25 * y)
    yf = -1.25 + 0.5 * np.arange(fine.shape[0])    # children of parents -1 ..: a quarter cell
    xf = -1.25 + 0.5 * np.arange(fine.shape[1])    # either side of each parent centre
    assert np.allclose(fine, 3.0 + 0.5 * xf[None, :] - 0.25 * yf[:, None])


@pytest.mark.parametrize("alpha", [-3.0, -1.5])
def test_single_source_matches_the_profile(alpha):
    shape, (x0, y0) = (700, 900), (211.3, 340.7)                  # off the pixel grid
    terms = [(lambda level: (np.array([x0]), np.array([y0]), np.array([2.0])),
              lambda level, r: np.maximum(r, 1.0) ** alpha)]
    field = far_field(shape, terms, reach_px=np.hypot(*shape))
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(xx - x0, yy - y0)
    exact = 2.0 * r ** alpha * (1.0 - level_weight(r, 0))         # rings >= 1 only
    far = r > 70
    assert np.abs(field[far] - exact[far]).max() < 0.004 * (2.0 * r[far] ** alpha).max()
    assert np.abs((field[far] - exact[far]) / (2.0 * r[far] ** alpha)).max() < 0.004
    assert np.abs(field[r < R0]).max() < 0.004 * 2.0 * R0 ** alpha   # ~nothing inside ring 0


def test_sources_add_and_off_frame_sources_count():
    shape = (300, 400)
    prof = lambda level, r: np.maximum(r, 1.0) ** -2.0            # noqa: E731
    xs, ys, fs = np.array([50.0, -900.0]), np.array([120.0, 2000.0]), np.array([1.0, 50.0])
    both = far_field(shape, [(lambda level: (xs, ys, fs), prof)], reach_px=4000.0)
    one = [far_field(shape, [(lambda level, i=i: (xs[i:i + 1], ys[i:i + 1], fs[i:i + 1]), prof)],
                     reach_px=4000.0) for i in range(2)]
    assert np.allclose(both, one[0] + one[1], rtol=1e-5, atol=1e-12)
    r = np.hypot(np.arange(400)[None, :] + 900.0, np.arange(300)[:, None] - 2000.0)
    assert np.allclose(one[1], 50.0 * r ** -2.0, rtol=0.004)      # a source 2000 px off the frame
