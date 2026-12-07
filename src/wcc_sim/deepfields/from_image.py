"""Route 1 (preferred): a deep field from the pixels of a real image.

The image itself goes into the simulation as a :class:`wcc_sim.ImageComponent`,
reprojected onto the WCC frame and observed through the WCC PSF, pixels and
noise. Nothing is modelled, so clumps, spiral arms, mergers and the faint
galaxies no catalog lists are all kept. The price: WCC cannot show detail or
depth that is not in the input, so the mock inherits its resolution and its
noise floor, and each image is taken to be in the WCC band it is simulated in.

    from wcc_sim import detector_frame, empty_catalog, simulate_field
    from wcc_sim.deepfields import from_image
    frame = detector_frame("zwo:r", (189.19273, 62.19544), shape=(2048, 3072))
    comp, t_hst = from_image.hst_component(frame, "goods-n")             # F606W as zwo:r, HST's exposure
    field = simulate_field(*frame.pointing, sensorfilter="zwo:r", exptime=t_hst, shape=frame.shape,
                           extended_sources=[comp], catalog=empty_catalog())

Two steps prepare an image (:func:`image_component`): its sky is removed,
then everything away from detected light is set to zero. ``ImageComponent``
clips negative pixels, so without them the positive half of the input noise
would enter the mock as frozen sky signal.

The other route, a catalog of sources drawn as model profiles, is
:mod:`wcc_sim.deepfields.from_catalog`.
"""

import numpy as np

from . import hst

#: The HST band simulated as each WCC filter: the closest ACS band.
HST_BAND = {"zwo:g": "f435w", "zwo:r": "f606w", "zwo:i": "f814w", "zwo:z": "f850lp"}


def mask_to_sources(data, nsigma=3.0, smooth_sigma_px=2.0, dilate_px=4, min_area_px=30):
    """`data` with everything away from detected light set to zero.

    Connected regions of the smoothed image above `nsigma` times its noise and
    at least `min_area_px` pixels large are kept, grown by `dilate_px`, noise
    inside them included; the rest becomes zero. The size cut matters: at 3
    sigma about one island in 50 of that size is noise (estimated from the
    islands of the negative image of an HST mosaic), against about one in five
    at 2.5 sigma. The sky must be removed first (:func:`image_component`).
    """
    from astropy.stats import sigma_clipped_stats
    from scipy.ndimage import binary_dilation, gaussian_filter, label

    data = np.asarray(data, dtype=float)
    smooth = gaussian_filter(np.nan_to_num(data), smooth_sigma_px)
    _, _, sigma = sigma_clipped_stats(smooth, sigma=3)
    labels, n = label(smooth > nsigma * sigma)
    if n == 0:
        return np.zeros_like(data)
    big = np.bincount(labels.ravel())[1:] >= min_area_px
    keep = binary_dilation(np.isin(labels, np.where(big)[0] + 1), iterations=dilate_px)
    return np.where(keep, data, 0.0)


def image_component(data, wcs, zp_ab, subtract_sky=True, mask=True, **kwargs):
    """A calibrated image as a :class:`wcc_sim.ImageComponent`, ready for ``simulate_field``.

    A pixel value v has AB magnitude ``zp_ab - 2.5 log10(v)``. The sky is
    removed first (:func:`wcc_sim.deepfields.images.subtract_background`; a
    sky left above zero, 0.2-0.4 of the pixel noise in GOODS-N F435W and
    F814W, lets noise through the next step), then everything away from
    detected light is set to zero (:func:`mask_to_sources`). `kwargs` go to
    ``ImageComponent`` (``template``, ``ebv``).
    """
    from wcc_sim import ImageComponent

    from .images import subtract_background

    data = np.asarray(data, dtype=float)
    if subtract_sky:
        scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0)
        data = subtract_background(data, scale)
    if mask:
        data = mask_to_sources(data)
    return ImageComponent(data, wcs, zp_ab, **kwargs)


def frame_box(frame, margin_arcsec=2.0):
    """``(ra, dec, width_arcsec, height_arcsec)`` of a north-up box around a detector frame.

    The box contains the whole frame, rotated or not, plus `margin_arcsec` on
    every side, so a cutout of it covers every WCC pixel.
    """
    ny, nx = frame.shape
    ra0, dec0 = (float(v) for v in frame.wcs.pixel_to_world_values((nx - 1) / 2.0, (ny - 1) / 2.0))
    xs, ys = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5]), np.array([-0.5, -0.5, ny - 0.5, ny - 0.5])
    ra, dec = frame.wcs.pixel_to_world_values(xs, ys)
    east = ((np.asarray(ra) - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 3600.0
    north = (np.asarray(dec) - dec0) * 3600.0
    return (ra0, dec0, 2 * np.abs(east).max() + 2 * margin_arcsec, 2 * np.abs(north).max() + 2 * margin_arcsec)


def hst_component(frame, field, sensorfilter=None, band=None, cache_dir=None, **kwargs):
    """The HST image of a field over a WCC frame, as an ``ImageComponent``, and HST's exposure [s].

    `band` defaults to the HST band of `sensorfilter` (:data:`HST_BAND`;
    `sensorfilter` defaults to the frame's); the cutout comes from CANDELS or
    GOODS (:func:`wcc_sim.deepfields.hst.fetch_cutout`) and is prepared by
    :func:`image_component` (`kwargs`). The exposure is HST's over the frame
    (:func:`wcc_sim.deepfields.hst.exposure_time`), a natural first choice for
    the WCC ``exptime``.
    """
    sensorfilter = sensorfilter or frame.sensorfilter
    if band is None:
        if sensorfilter not in HST_BAND:
            raise ValueError(f"no HST band for {sensorfilter!r}; give band= (HST_BAND: {HST_BAND})")
        band = HST_BAND[sensorfilter]
    ra, dec, width, height = frame_box(frame)
    data, wcs, zp_ab, _ = hst.fetch_cutout(ra, dec, width, height, band, field, cache_dir=cache_dir)
    ny, nx = frame.shape
    pix = frame.plate_scale_mas / 1000.0
    exptime = hst.exposure_time(field, band, ra, dec, nx * pix, ny * pix, cache_dir=cache_dir)
    return image_component(data, wcs, zp_ab, **kwargs), exptime
