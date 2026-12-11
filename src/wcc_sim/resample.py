"""Flux-conserving resampling of a user image onto a detector-aligned sub-grid.

The image renderer convolves on a grid with k x k sub-pixels per detector
pixel, aligned with the detector (same orientation, pixel edges coinciding).
This module only does the geometry: it takes an image with a celestial WCS,
cuts out the detector pixels it covers, and redistributes its flux onto that
sub-grid. Optics (PSF, wings) are applied afterwards.

Sub-pixel convention (k odd): detector pixel i, centre at 0-based coordinate
i, spans [i - 0.5, i + 0.5) and holds sub-pixels k*(i - x0) + p, p = 0..k-1,
whose centres sit at i + (p - (k - 1)/2) / k. An odd k puts one sub-pixel
exactly on every detector-pixel centre.

Pixel values are treated as flux per pixel (not per area): the sum over the
returned cutout equals the input sum when the image lies on the detector.
"""

import math
import warnings
from typing import NamedTuple

import numpy as np
from astropy.wcs.utils import proj_plane_pixel_area

#: Finest sub-grid: the pipeline's PSF is oversampled 11x, and 1.5 mas
#: sub-pixels are already far below lambda/D (~41 mas in the r band).
MAX_SUBGRID = 11

#: Sample points per image edge when projecting the outline onto the detector;
#: catches edges that bow under a rotated or differently projected WCS.
_EDGE_SAMPLES = 17

#: float64 arrays alive at the peak of SkyImageComponent.rate_map (e-/s copy of the
#: input + resample_to_subgrid), per sub-pixel and per input pixel. Peak
#: resident set size (RSS) values are estimated via scripts/calibrate_peak_memory_use.py.
PEAK_FLOATS_PER_SUBPIXEL = 9
PEAK_FLOATS_PER_INPUT_PIXEL = 14


class Subgrid(NamedTuple):
    """Cutout on a detector-aligned sub-grid: `data` has shape ((y1 - y0) * k, (x1 - x0) * k).

    `data` is in the input's units per sub-pixel (e-/s after
    SkyImageComponent.rate_map). k = 1 means detector resolution, e.g. the output of
    Subgrid.render.
    """

    data: np.ndarray   # value per sub-pixel, in the input's units
    y0: int            # detector pixel of the cutout's first row
    x0: int            # detector pixel of the cutout's first column
    k: int             # sub-pixels per detector pixel (odd)
    total_in: float    # input sum, before clipping to the detector

    def render(self, members):
        """PSF-convolve the light of this sub-grid with weighted PSF members and bin it to
        detector pixels: sum_j (self * w_j) convolved with P_j.

        members: [(psf_k, wing, blend, wy, wx)], one tuple per PSF member j: the member
        oversampled by the same k as this sub-grid, its wing model and precomputed crossfade
        (render.wing_blend; None, None without wings), and its weights per sub-pixel row (wy,
        length data.shape[0]) and column (wx, length data.shape[1]) of this sub-grid, so
        w_j = wy[:, None] * wx[None, :]; scalars are allowed. A plain PSF is the single member
        [(psf_k, wing, blend, 1.0, 1.0)] and is convolved exactly as before (bit-identical).
        With several members, each weighted input is cropped to the non-zero support of its
        weights in whole detector pixels (multiples of k sub-pixels, so the polyphase phases
        data[p::k, q::k] stay aligned), convolved, and the outputs are added at their own
        origins. Returns a Subgrid with k = 1 whose origin is shifted by half of the largest
        stamp (the convolution's border); total_in is passed through.
        """
        from .psf import unit_weights

        if len(members) == 1 and unit_weights(members[0][3], members[0][4]):
            return self._convolve(*members[0][:3])
        k = int(self.k)
        ny, nx = self.data.shape
        half = max(m[0].shape[0] // k for m in members) // 2        # largest stamp
        out = np.zeros((ny // k + 2 * half, nx // k + 2 * half))
        oy, ox = self.y0 - half, self.x0 - half                    # detector pixel of out[0, 0]
        for psf_k, wing, blend, wy, wx in members:
            wy = np.broadcast_to(np.asarray(wy, dtype=float), (ny,))
            wx = np.broadcast_to(np.asarray(wx, dtype=float), (nx,))
            iy, ix = np.flatnonzero(wy), np.flatnonzero(wx)
            if iy.size == 0 or ix.size == 0:
                continue
            r0, r1 = iy[0] // k * k, (iy[-1] // k + 1) * k          # whole detector pixels
            c0, c1 = ix[0] // k * k, (ix[-1] // k + 1) * k
            data = self.data[r0:r1, c0:c1] * wy[r0:r1, None] * wx[None, c0:c1]
            part = Subgrid(data, self.y0 + r0 // k, self.x0 + c0 // k, k, 0.0)._convolve(
                psf_k, wing, blend)
            h, w = part.data.shape
            out[part.y0 - oy:part.y0 - oy + h, part.x0 - ox:part.x0 - ox + w] += part.data
        return Subgrid(out, oy, ox, 1, self.total_in)

    def _convolve(self, psf_k, wing=None, blend=None):
        """Convolve this sub-grid with one PSF and bin it to detector pixels (used by render).

        `psf_k` is the PSF oversampled by the same k as this sub-grid. Polyphase
        rendering: the sub-pixels at offset (p, q) inside their detector pixel all use
        the same shifted stamp (render.unit_stamp), so data[p::k, q::k] is convolved
        with it and the k*k results are summed. Identical to one add_star(floor_e=None)
        per sub-pixel, at detector resolution only. No halo is drawn beyond the stamp
        (as in render_extended). `wing`, `blend`: wing model and its precomputed
        crossfade (render.wing_blend), as for add_star. Returns a Subgrid with k = 1
        whose origin is shifted by half a stamp (the convolution's border); total_in is
        passed through.
        """
        from scipy.signal import oaconvolve

        from .render import unit_stamp, wing_blend

        k = int(self.k)
        if psf_k.shape[0] % k or psf_k.shape[0] != psf_k.shape[1]:
            raise ValueError(f"PSF shape {psf_k.shape} is not square with a multiple of "
                             f"k = {k} samples per side")
        n_stamp = psf_k.shape[0] // k
        if n_stamp % 2 == 0:
            raise ValueError(f"PSF stamp must be odd, got {n_stamp} px")
        half = n_stamp // 2
        if wing is not None and blend is None:
            blend = wing_blend(n_stamp, wing)
        shift = (k - 1) // 2
        out = None
        for p in range(k):
            for q in range(k):
                stamp = unit_stamp(psf_k, q - shift, p - shift, k, wing, blend)
                part = oaconvolve(np.asarray(self.data[p::k, q::k], dtype=float), stamp,
                                  mode="full")
                out = part if out is None else out + part
        if wing is not None:
            out = out / wing.flux_norm(float(half))
        return Subgrid(out, self.y0 - half, self.x0 - half, 1, self.total_in)


def pixel_scale_mas(wcs):
    """Mean pixel side [mas] of a celestial WCS (sqrt of the pixel area)."""
    return math.sqrt(proj_plane_pixel_area(wcs.celestial)) * 3.6e6


def choose_subgrid(input_scale_mas, det_scale_mas, override=None):
    """Sub-pixels per detector pixel: the scale ratio rounded up to odd, 1..11.

    `override` is used as given, but must be a positive odd integer.
    """
    if override is not None:
        k = int(override)
        if k != override or k < 1 or k % 2 == 0:
            raise ValueError(f"subgrid must be a positive odd integer, got {override!r}")
        return k
    # the tolerance keeps an exact ratio (e.g. 3.0) from rounding up to 4 -> 5
    k = max(1, math.ceil(det_scale_mas / input_scale_mas - 1e-9))
    if k % 2 == 0:
        k += 1
    return min(k, MAX_SUBGRID)


def _outline_on_detector(img_wcs, img_shape, det_wcs):
    """Detector (x, y) of points along the image's outer pixel edges."""
    ny, nx = img_shape
    t = np.linspace(0.0, 1.0, _EDGE_SAMPLES)
    xs = np.concatenate([-0.5 + t * nx, np.full_like(t, nx - 0.5),
                         -0.5 + t * nx, np.full_like(t, -0.5)])
    ys = np.concatenate([np.full_like(t, -0.5), -0.5 + t * ny,
                         np.full_like(t, ny - 0.5), -0.5 + t * ny])
    ra, dec = img_wcs.celestial.pixel_to_world_values(xs, ys)
    return det_wcs.world_to_pixel_values(ra, dec)


def _box(x, y):
    """Smallest (y0, y1, x0, x1), ends exclusive, of pixels containing x, y."""
    return (int(math.floor(np.min(y) + 0.5)), int(math.floor(np.max(y) + 0.5)) + 1,
            int(math.floor(np.min(x) + 0.5)), int(math.floor(np.max(x) + 0.5)) + 1)


def footprint(img_wcs, img_shape, det_wcs, det_shape):
    """Detector pixels (y0, y1, x0, x1) covered by the image, or None if off-frame.

    Ends are exclusive and the box is clipped to the frame.
    """
    x, y = _outline_on_detector(img_wcs, img_shape, det_wcs)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None  # outline does not project (e.g. > 90 deg from the pointing)
    y0, y1, x0, x1 = _box(x, y)
    ny, nx = det_shape
    y0, y1 = max(y0, 0), min(y1, ny)
    x0, x1 = max(x0, 0), min(x1, nx)
    if y0 >= y1 or x0 >= x1:
        return None
    return y0, y1, x0, x1


def subgrid_wcs(det_wcs, y0, x0, ny, nx, k):
    """WCS of the sub-grid over detector pixels [y0, y0 + ny) x [x0, x0 + nx).

    Same projection and orientation as `det_wcs`, pixel scale divided by k.
    FITS CRPIX c (1-based) maps to sub-grid CRPIX k * (c - x0 - 0.5) + 0.5.
    """
    w = det_wcs.deepcopy()
    crpix = np.asarray(w.wcs.crpix, dtype=float)
    w.wcs.crpix = [k * (crpix[0] - x0 - 0.5) + 0.5, k * (crpix[1] - y0 - 0.5) + 0.5]
    if w.wcs.has_cd():
        w.wcs.cd = np.asarray(w.wcs.cd) / k
    else:
        w.wcs.cdelt = np.asarray(w.wcs.cdelt) / k
    w.array_shape = (ny * k, nx * k)
    return w


def resample_peak_bytes(img_shape, box, k):
    """Estimated peak memory [bytes] of resample_to_subgrid; 0 if box is None.

    img_shape : shape of the input image (n_in pixels)
    box : (y0, y1, x0, x1) footprint on the detector [detector px]
    k : sub-grid factor; the sub-grid holds n_sub sub-pixels
    """
    if box is None:
        return 0
    y0, y1, x0, x1 = box
    n_sub = (y1 - y0) * (x1 - x0) * k * k     # footprint area x k**2
    n_in = int(np.prod(img_shape))           # input pixels
    return 8 * (PEAK_FLOATS_PER_SUBPIXEL * n_sub + PEAK_FLOATS_PER_INPUT_PIXEL * n_in)


def resample_to_subgrid(data, img_wcs, det_wcs, det_shape, k):
    """Resample `data` (flux per pixel, celestial `img_wcs`) onto the detector sub-grid.

    Uses reproject's exact spherical-polygon overlap, which conserves surface
    brightness, and rescales by the sub-pixel / input-pixel area ratio so the
    result is flux per sub-pixel. Returns a `Subgrid`, or None (with a
    warning) if the image misses the detector; warns when part of it falls
    off the frame.
    """
    try:
        from reproject import reproject_exact
    except ImportError as err:
        raise ImportError(
            "resampling user images needs the 'reproject' package; "
            "install it with: pip install 'wcc-sim[image]'"
        ) from err

    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {data.shape}")
    img_wcs = img_wcs.celestial
    total_in = float(data.sum())

    box = footprint(img_wcs, data.shape, det_wcs, det_shape)
    if box is None:
        warnings.warn("image does not overlap the detector; nothing to resample",
                      UserWarning, stacklevel=2)
        return None
    y0, y1, x0, x1 = box

    sub_wcs = subgrid_wcs(det_wcs, y0, x0, y1 - y0, x1 - x0, k)
    mean, covered = reproject_exact((data, img_wcs), sub_wcs,
                                    shape_out=((y1 - y0) * k, (x1 - x0) * k))
    # reproject_exact returns the mean over the *covered* part of each
    # sub-pixel; weighting by the covered fraction stops sub-pixels on the
    # image edge from counting as fully lit.
    fine = np.nan_to_num(mean * covered, nan=0.0)
    fine *= proj_plane_pixel_area(sub_wcs) / proj_plane_pixel_area(img_wcs)

    x, y = _outline_on_detector(img_wcs, data.shape, det_wcs)
    if _box(x, y) != box:  # the frame edge clipped the image
        kept = float(fine.sum())
        lost = 1.0 - kept / total_in if total_in else 0.0
        warnings.warn(f"image extends beyond the detector; {lost:.2%} of its "
                      "flux falls outside the frame and is dropped",
                      UserWarning, stacklevel=2)
    return Subgrid(fine, y0, x0, k, total_in)
