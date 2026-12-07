"""One brightness unit, one pixel grid, and colour pictures for HST, Legacy Surveys and WCC images.

Every image is brought to **nanomaggies per arcsec^2**, an AB surface
brightness (a source of AB magnitude m has 10**(0.4 (22.5 - m)) nanomaggies),
so the three telescopes can be shown and compared on one scale:

    hst_sb = nanomaggies_per_arcsec2(data, zp_ab, 0.030)             # HST e-/s, 30 mas pixels
    ls_sb = data / 0.262**2                                         # Legacy Surveys cutouts are nanomaggies per pixel
    wcc_sb = wcc_nanomaggies_per_arcsec2(field.image_e - sky_e, exptime, "zwo:r", 0.01687)

Colour pictures follow Lupton et al. (2004) via astropy's ``make_lupton_rgb``:
the sky of each band is removed with photutils' ``Background2D`` (galaxies
masked, so their outskirts survive), the bands are balanced so galaxies look
neutral on average, and the black point sits a few times above the sky noise
so empty sky stays dark. Legacy Surveys bands resampled to a fine grid get
their colour smoothed over about one Legacy Surveys pixel and faded to grey
where the light is faint (``COLOUR_PRESETS["legacysurvey_fine"]``).
"""

import numpy as np
from astropy.stats import SigmaClip, sigma_clipped_stats

#: Keyword sets of :func:`colour_image` for each kind of picture: HST and WCC
#: (sharp, deep), Legacy Surveys on its own ~0.1" grid, and Legacy Surveys
#: resampled to the 17 mas WCC grid, whose resampled noise would otherwise
#: show as galaxy-sized coloured blobs.
COLOUR_PRESETS = {
    "hst": dict(Q=8, stretch=10.0, black=1.0, soft=0),
    "wcc": dict(Q=8, stretch=10.0, black=1.0, soft=0),
    "legacysurvey": dict(Q=10, stretch=15.0, black=1.5, soft=0),
    "legacysurvey_fine": dict(Q=10, stretch=8.0, black=2.5, sharp=0, soft=20),
}


def nanomaggies_per_arcsec2(data, zp_ab, pixel_arcsec):
    """Surface brightness of an image whose pixel value v has AB magnitude ``zp_ab - 2.5 log10(v)``."""
    return np.asarray(data, dtype=float) * 10.0 ** (0.4 * (22.5 - zp_ab)) / pixel_arcsec**2


def wcc_nanomaggies_per_arcsec2(electrons, exptime, sensorfilter, pixel_arcsec):
    """Surface brightness of a WCC image in electrons (sky and dark removed) taken for `exptime` seconds.

    Uses the count rate of an AB-flat source in the WCC band (:func:`wcc_sim.starflux.rate_for_ab`).
    """
    from wcc_sim.starflux import REF_MAG, rate_for_ab

    rate_ref = rate_for_ab(REF_MAG, sensorfilter)          # e-/s of an AB = REF_MAG source
    nmgy_ref = 10.0 ** (0.4 * (22.5 - REF_MAG))
    return nmgy_ref * np.asarray(electrons, dtype=float) / exptime / rate_ref / pixel_arcsec**2


def bin_image(data, n):
    """Mean of n x n pixel blocks; a partial last row or column is dropped."""
    data = np.asarray(data)
    ny, nx = data.shape[0] // n, data.shape[1] // n
    return data[:ny * n, :nx * n].reshape(ny, n, nx, n).mean(axis=(1, 3))


def bin_wcs(wcs, n):
    """WCS of an image binned n x n with :func:`bin_image`."""
    out = wcs.deepcopy()
    out.wcs.crpix = (wcs.wcs.crpix - 0.5) / n + 0.5        # FITS pixel j covers (j-1)n+1 .. jn
    if wcs.wcs.has_cd():
        out.wcs.cd = wcs.wcs.cd * n
    else:
        out.wcs.cdelt = wcs.wcs.cdelt * n
    return out


def regrid(data, wcs, out_wcs, shape):
    """Bilinear reprojection of an image onto another WCS; NaN outside the input (needs reproject)."""
    from reproject import reproject_interp

    return reproject_interp((data, wcs), out_wcs, shape_out=shape, order="bilinear")[0]


def subtract_background(img, scale, box_arcsec=4.0, grow_arcsec=0.17):
    """The image minus its sky level, from photutils' ``Background2D``.

    Sources are detected (2 sigma, 10 pixels) and masked, grown by
    `grow_arcsec`, before the sky is measured in boxes of `box_arcsec`; large
    boxes and the mask keep the faint outskirts of galaxies from being
    subtracted. `scale` is arcsec per pixel. Empty (NaN) pixels are ignored and
    returned as 0.
    """
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import detect_sources, detect_threshold
    from photutils.utils import circular_footprint

    img = np.asarray(img, dtype=float)
    empty = ~np.isfinite(img)
    filled = np.where(empty, np.nanmedian(img), img)
    threshold = detect_threshold(filled, n_sigma=2.0, sigma_clip=SigmaClip(sigma=3.0))
    found = detect_sources(filled, threshold, n_pixels=10)
    grow = max(1, round(grow_arcsec / scale))
    mask = (found.make_source_mask(footprint=circular_footprint(radius=grow)) if found
            else np.zeros_like(empty))
    box = max(16, round(box_arcsec / scale))
    sky = Background2D(filled, (box, box), filter_size=(3, 3), sigma_clip=SigmaClip(sigma=3.0),
                       bkg_estimator=MedianBackground(), mask=mask, coverage_mask=empty,
                       exclude_percentile=50, fill_value=0.0).background
    return np.where(empty, 0.0, filled - sky)


def colour_image(red, green, blue, scale, preset=None, Q=5, stretch=8.0, black=2.5, sharp=1.5,
                 soft=4.0, grey_below=3.0, full_above=10.0):
    """One colour picture (ny, nx, 3 uint8) from three bands, reddest first.

    `preset` names a keyword set of :data:`COLOUR_PRESETS` (``"hst"``,
    ``"wcc"``, ``"legacysurvey"``, ``"legacysurvey_fine"``), which overrides
    the other keywords; `scale` is arcsec per pixel. Steps:

    1. the sky of each band is removed (:func:`subtract_background`);
    2. the bands are scaled so that the median detected pixel is neutral grey;
    3. with `soft` > 0 the colour is smoothed over `soft` pixels but the
       brightness only over `sharp`, so colour noise stops speckling while the
       detail stays; the colour fades to grey below `grey_below` sigma of the
       smoothed light (full colour above `full_above`), so a noise bump is not
       painted in one band's colour. ``soft=0`` skips this step;
    4. ``make_lupton_rgb`` with white at `stretch` and black at `black` times
       the sky noise of the summed intensity; `Q` softens the asinh stretch.
    """
    from astropy.visualization import make_lupton_rgb
    from scipy.ndimage import gaussian_filter

    if preset is not None:
        settings = dict(Q=Q, stretch=stretch, black=black, sharp=sharp, soft=soft)
        settings.update(COLOUR_PRESETS[preset])
        Q, stretch, black, sharp, soft = (settings[k] for k in ("Q", "stretch", "black", "sharp", "soft"))
    chans = [subtract_background(c, scale) for c in (red, green, blue)]
    ref = [gaussian_filter(c, 2) for c in chans]
    noise = [sigma_clipped_stats(c, sigma=3)[2] for c in ref]
    bright = sum(c / n for c, n in zip(ref, noise)) > 5 * np.sqrt(3)
    chans = [c * np.median(ref[1][bright]) / np.median(r[bright]) for c, r in zip(chans, ref)]
    if soft:
        light = gaussian_filter(sum(chans), sharp)
        smooth = [gaussian_filter(c, soft) for c in chans]
        total = sum(smooth)
        snr = total / sigma_clipped_stats(total, sigma=3)[2]
        w = np.clip((snr - grey_below) / (full_above - grey_below), 0, 1)     # 0: grey, 1: full colour
        chans = [light * (w * c / np.where(snr > grey_below, total, 1.0) + (1 - w) / 3) for c in smooth]
    sky = sigma_clipped_stats(sum(chans) / 3, sigma=3)[2]
    return make_lupton_rgb(*chans, Q=Q, stretch=stretch * sky, minimum=black * sky)


def grey(img, soft=20.0, hi_pct=99.7):
    """Black-and-white display stretch in [0, 1] that shows faint and bright light at once.

    asinh with black half a sky-sigma below the sky median and white at the
    `hi_pct` percentile; `soft` sets how far the asinh curve bends.
    """
    img = np.asarray(img, dtype=float)
    good = np.isfinite(img)
    med, sig = sigma_clipped_stats(img[good], sigma=3)[1:]
    lo, hi = med - 0.5 * sig, np.nanpercentile(img[good], hi_pct)
    stretched = np.arcsinh((np.nan_to_num(img, nan=lo) - lo) / (hi - lo) * soft) / np.arcsinh(soft)
    return np.clip(stretched, 0, 1)
