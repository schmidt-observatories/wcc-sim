"""Far field of many point sources with a smooth radial profile, on nested grids.

The light a source puts at radius r is ``flux * profile(r)``. Summing that over
every source at every pixel costs (sources x pixels). The profile is smooth
away from the source, so it does not need full resolution everywhere: at radius
r a grid of spacing r / 32 reproduces a power law to about 0.1% under bilinear
interpolation. This module therefore splits the profile into octave rings with
a smooth partition of unity in log r,

    profile(r) = sum_j profile(r) * w_j(r),     w_j centred on R0 * 2**j,

and evaluates ring j on a grid of 2**j x 2**j detector pixels: the sources are
deposited on that grid (cloud-in-cell, which keeps their flux and centroid) and
convolved with the ring kernel, 257 x 257 cells at every level. The levels are
then added from coarse to fine, each bilinearly upsampled by two. The cost is a
few convolutions whose total size is 1/3 of the frame, whatever the number of
sources and however far the profile reaches.

Ring 0 (r < 2 R0 = 128 px) needs the detector grid itself and is left to the
caller, who knows which sources are bright enough to matter there
(level_weight(r, 0) is its weight).
"""

import numpy as np
from scipy.signal import oaconvolve

#: Radius [px] where ring 0 hands over to ring 1; ring j is centred on R0 * 2**j
#: and spans a factor 2 either side, so its grid has >= 32 cells per radius.
R0 = 64
#: Kernel half-width in cells: ring j ends at 2 * R0 * 2**j = HALF cells.
HALF = 2 * R0
_MARGIN = 2   # cells kept around the frame at each level, for the upsampling


def level_weight(r, level, top=False):
    """Weight of ring `level` at radius r [px]; the rings sum to 1 at every r.

    cos^2 in log2(r), so neighbouring rings cross-fade over one octave. Ring 0
    is 1 inside R0; the `top` ring is 1 outside its centre.
    """
    u = np.log2(np.maximum(np.asarray(r, dtype=float), 1e-9) / (R0 * 2.0 ** level))
    w = np.cos(0.5 * np.pi * np.clip(u, -1.0, 1.0)) ** 2
    if level == 0:
        w = np.where(u <= 0.0, 1.0, w)
    if top:
        w = np.where(u >= 0.0, 1.0, w)
    return w


def top_level(reach_px):
    """Coarsest ring needed for a profile that reaches `reach_px` (>= 1)."""
    return max(1, int(np.ceil(np.log2(max(float(reach_px), 1.0) / HALF))))


def _deposit(x, y, flux, b, n_y, n_x):
    """Cloud-in-cell deposit of sources at detector (x, y) on the level grid, padded."""
    pad = HALF + _MARGIN
    shape = (n_y + 2 * pad, n_x + 2 * pad)
    cx = (np.asarray(x, dtype=float) + 0.5) / b - 0.5 + pad    # cell n is centred on
    cy = (np.asarray(y, dtype=float) + 0.5) / b - 0.5 + pad    # detector (n + 0.5) b - 0.5
    ix, iy = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
    fx, fy = cx - ix, cy - iy
    ok = (ix >= 0) & (ix < shape[1] - 1) & (iy >= 0) & (iy < shape[0] - 1)
    ix, iy, fx, fy, flux = ix[ok], iy[ok], fx[ok], fy[ok], np.asarray(flux, dtype=float)[ok]
    grid = np.zeros(shape[0] * shape[1])
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            grid += np.bincount((iy + dy) * shape[1] + ix + dx, weights=flux * wy * wx,
                                minlength=grid.size)
    return grid.reshape(shape)


def _upsample2(a):
    """Bilinear x2 upsampling of a level field (with its 2-cell margin) to the next level."""
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0)
        mid, left, right = a[1:-1], a[:-2], a[2:]
        out = np.empty((2 * mid.shape[0],) + mid.shape[1:], dtype=a.dtype)
        out[0::2] = 0.75 * mid + 0.25 * left      # child 2n sits a quarter cell left
        out[1::2] = 0.75 * mid + 0.25 * right
        a = np.moveaxis(out, 0, axis)
    return a


def far_field(shape, terms, reach_px):
    """Rings >= 1 of the far field of point sources, on the (ny, nx) detector grid [float32].

    terms : list of (sources, kernel)
        sources(level) -> (x, y, flux): detector positions [px] and fluxes of the
        point sources to use at that level (a caller may merge sources that are
        close on the level's scale); kernel(level, r) -> profile at radius r [px],
        per detector pixel and per unit flux, without the ring weight.
    reach_px : float
        Largest radius at which any source still contributes to the frame.
    """
    ny, nx = shape
    top = top_level(reach_px)
    acc = None
    for level in range(top, 0, -1):
        b = 2 ** level
        n_y, n_x = -(-ny // b), -(-nx // b)
        offsets = np.arange(-HALF, HALF + 1) * float(b)
        r = np.hypot(offsets[:, None], offsets[None, :])
        w = level_weight(r, level, top=(level == top))
        field = np.zeros((n_y + 2 * _MARGIN, n_x + 2 * _MARGIN))
        for sources, kernel in terms:
            x, y, flux = sources(level)
            if not len(flux):
                continue
            grid = _deposit(x, y, flux, b, n_y, n_x)
            if grid.any():
                field += oaconvolve(grid, kernel(level, r) * w, mode="valid")
        if acc is not None:
            field += _upsample2(acc)[:field.shape[0], :field.shape[1]]
        acc = field
    out = _upsample2(acc.astype(np.float32))
    return out[_MARGIN:_MARGIN + ny, _MARGIN:_MARGIN + nx]
