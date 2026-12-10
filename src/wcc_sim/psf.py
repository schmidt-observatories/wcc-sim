"""Render a wcc_etc PSF on wcc-sim's oversampled grid.

A PSF is any wcc_etc PSFSource (AiryPSF, DefocusPSF, CustomPSF,
PolychromaticPSF, ...): its render(ctx) returns a detector-sampled PSF; we get
an oversampled one by describing a finer detector to the context (pixel size
and plate scale divided by `oversample`, npix multiplied by it). Jitter blur is
applied by wcc_etc at the fine plate scale.

The sensorfilter's own PSF is wcc_etc's `sim.default_psf` (set by
Simulation.from_sensorfilter: Airy, or the Huygens defocus PSF of a
permanently defocused sensor). The few properties wcc-sim needs are derived
from the PSF object (default_stamp, has_wavelength_model, psf_focus, psf_key). The
focus route (make_psf_source, render_oversampled_psf) is kept until focus= is
dropped.
"""

import os
import warnings

import numpy as np
from scipy.ndimage import shift as _nd_shift
from wcc_etc import DEFOCUS_1WAVE_PATH, DEFOCUS_2WAVE_PATH, AiryPSF, DefocusPSF
from wcc_etc.psfsim import DetectorPSFContext, PSFSource

# Detector-pixel stamp sizes (odd). Defocus Huygens data spans ~272 IMX px.
# The in-focus Airy PSF needs ~129 px to hold >=99.5% of the (jitter-blurred)
# energy; a 65 px stamp truncates ~1.3% of the wing energy.
DEFAULT_STAMP = {0: 129, 1: 257, 2: 257}


def make_psf_source(focus):
    if focus == 0:
        return AiryPSF()
    if focus == 1:
        return DefocusPSF(DEFOCUS_1WAVE_PATH)
    if focus == 2:
        return DefocusPSF(DEFOCUS_2WAVE_PATH)
    raise ValueError(f"focus must be 0, 1, or 2 (waves of defocus), got {focus!r}")


def resolve_psf(sim, focus=None, psf=None, *, sensorfilter=None):
    """The PSF of an entry point: psf=, else focus=, else sim.default_psf.

    `focus` and `psf` are mutually exclusive. `psf` is any wcc_etc PSFSource;
    if it names a sensorfilter (attribute `sensorfilter`) it must be the
    frame's (check_psf_for).
    """
    if psf is not None and focus is not None:
        raise ValueError("give either focus= or psf=, not both")
    if psf is not None:
        if not isinstance(psf, PSFSource):
            raise TypeError(f"psf must be a wcc_etc PSFSource, got {type(psf).__name__}")
        check_psf_for(psf, sensorfilter)
        return psf
    if focus is not None:
        return make_psf_source(focus)
    return sim.default_psf


def check_psf_for(psf, sensorfilter):
    """ValueError if the PSF was made for another sensorfilter than the frame's.

    A PSF product for one sensorfilter (e.g. a WFE product for zwo:halpha2)
    would otherwise be rescaled silently with the wrong reference wavelength
    on another one. PSFs without the attribute `sensorfilter` pass.
    """
    sf = getattr(psf, "sensorfilter", None)
    if sf is not None and sensorfilter is not None and sf != sensorfilter:
        raise ValueError(f"PSF is for sensorfilter {sf!r}, frame is {sensorfilter!r}")


def _nm_or_deprecated_m(wavelength_nm, wavelength_m, func):
    """wavelength_nm [nm], or the deprecated wavelength_m [m] converted to nm (with a
    DeprecationWarning); TypeError if both are given."""
    if wavelength_m is None:
        return wavelength_nm
    if wavelength_nm is not None:
        raise TypeError(f"{func}: give wavelength_nm, not also the deprecated wavelength_m")
    warnings.warn(f"{func}: wavelength_m is deprecated; use wavelength_nm [nm]",
                  DeprecationWarning, stacklevel=3)
    return float(wavelength_m) * 1e9


def default_stamp(psf, sim=None, jitter_sigma_mas=None, wavelength_m=None, *,
                  wavelength_nm=None):
    """Default stamp [detector px, odd]: the PSF's own, else 257 for a DefocusPSF, else 129.

    A PSF that knows its extent provides a method ``default_stamp_px(ctx)``,
    ``ctx`` the DetectorPSFContext of the detector at detector pitch (see
    detector_context; ``ctx.npix`` is the table value below, as a hint). It is
    asked when `sim` is given; its answer must be a positive odd integer.
    Otherwise the table DEFAULT_STAMP: 257 for a DefocusPSF, 129 for any other
    PSF. Callers keep stamp_npix= as an override. `wavelength_nm` [nm] goes into the
    context (detector_context); `wavelength_m` is deprecated.

    Usage: ``default_stamp(psf, sim)``.
    """
    wavelength_nm = _nm_or_deprecated_m(wavelength_nm, wavelength_m, "default_stamp")
    n = DEFAULT_STAMP[2] if isinstance(psf, DefocusPSF) else DEFAULT_STAMP[0]
    own = getattr(psf, "default_stamp_px", None)
    if own is None or sim is None:
        return n
    m = own(detector_context(sim, n, jitter_sigma_mas=jitter_sigma_mas,
                             wavelength_nm=wavelength_nm))
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1 or m % 2 == 0:
        raise ValueError(f"{type(psf).__name__}.default_stamp_px must return a positive odd "
                         f"integer, got {m!r}")
    return int(m)


def has_wavelength_model(psf):
    """True if the PSF follows ctx.wavelength_m: AiryPSF, wavelength_scaling "waves", or a
    PSF that declares it (attribute follows_wavelength = True, e.g. a PSF computed from a
    WFE map at the requested wavelength).

    DefocusPSF ("despace"), "none" and PolychromaticPSF (its own wavelengths)
    give the same PSF at every wavelength: no per-wavelength weighting.
    """
    return (isinstance(psf, AiryPSF)
            or getattr(psf, "wavelength_scaling", None) == "waves"
            or getattr(psf, "follows_wavelength", False) is True)


def unit_weights(wy, wx):
    """True if (wy, wx) are the weights of a plain PSF's single member (both scalars equal to 1).

    Purpose: lets callers skip the multiplication by the weights for a plain PSF, so its
    output stays bit-identical to the code before the field-dependent PSF.
    """
    return np.ndim(wy) == 0 and np.ndim(wx) == 0 and float(wy) == 1.0 and float(wx) == 1.0


def psf_focus(psf):
    """Focus [waves] of a PSF for the metadata (FOCUS card): DefocusPSF.defocus_waves, else 0."""
    if isinstance(psf, DefocusPSF):
        if psf.defocus_waves is None:
            raise ValueError(f"{psf.path}: DefocusPSF without defocus_waves, focus unknown")
        return int(round(psf.defocus_waves))
    return 0


def psf_key(psf):
    """Readable identity of a PSF for the metadata (PSFKEY card).

    str(psf.cache_key()) with file paths reduced to their file name and numpy
    scalars to Python numbers, so the key of a file-based PSF is the same on
    every installation. Equal keys mean equal PSF parameters and data file.
    A key holding an id() (a CustomPSF built from an array) is
    valid only in the process that wrote it.

    Usage: ``psf_key(make_psf_source(1))``.
    """
    def readable(v):
        if isinstance(v, tuple):
            return tuple(readable(x) for x in v)
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, os.PathLike) or (isinstance(v, str) and os.sep in v):
            return os.path.basename(os.fspath(v))
        return v
    return str(readable(psf.cache_key()))


def centroid_offset(psf):
    """(dx, dy) of the flux centroid from the grid centre (n-1)/2, in pixels."""
    n = psf.shape[0]
    i = np.arange(n, dtype=float)
    total = psf.sum()
    # elementwise sums, not `@`: numpy's Accelerate build on macOS raises
    # spurious divide-by-zero / overflow RuntimeWarnings from matmul here
    cx = (psf.sum(axis=0) * i).sum() / total
    cy = (psf.sum(axis=1) * i).sum() / total
    c = (n - 1) / 2.0
    return float(cx - c), float(cy - c)


def recenter_on_centroid(psf):
    """Shift `psf` so its flux centroid sits on the grid centre; renormalize.

    wcc_etc renders the Zemax Huygens defocus images about the chief ray
    (its fix for issue #18). The flux centroid of a defocused PSF still sits
    a little off the chief ray because the ring is asymmetric: +0.10 px for
    1 wave and +0.19 px for 2 waves along +Y on zwo. A centroider recovers
    the centroid, not the chief ray, so recentring on it makes the catalog
    position the quantity a centroider recovers (issue #18).
    """
    dx, dy = centroid_offset(psf)
    out = _nd_shift(psf, (-dy, -dx), order=1, mode="constant", cval=0.0)
    return out / out.sum()


def detector_context(sim, npix, oversample=1, jitter_sigma_mas=None, wavelength_m=None, *,
                     wavelength_nm=None):
    """DetectorPSFContext of an npix-px stamp on the sim's detector, `oversample` times finer.

    Pixel size and plate scale are divided by `oversample`, npix multiplied by
    it; jitter defaults to the telescope's, the wavelength to the sensor's
    central wavelength. With oversample=1 the context is at detector pitch (as
    passed to a PSF's default_stamp_px). `wavelength_nm` [nm] is converted here, and only
    here, into the context's ctx.wavelength_m [m] (the wcc_etc field); `wavelength_m` is
    deprecated.
    """
    wavelength_nm = _nm_or_deprecated_m(wavelength_nm, wavelength_m, "detector_context")
    sensor, telescope = sim.sensor, sim.telescope
    if jitter_sigma_mas is None:
        jitter_sigma_mas = float(telescope.jitter_sigma.to("mas").value)
    plate_mas = (
        sensor.get_plate_scale(telescope).to("arcsec/pix").value * 1000.0
    )
    return DetectorPSFContext(
        npix=npix * oversample,
        pixel_size_um=float(sensor.pixel_size.value) / oversample,
        plate_scale_mas=plate_mas / oversample,
        wavelength_m=(
            float(sensor.wavelength.to("m").value)
            if wavelength_nm is None
            else float(wavelength_nm) * 1e-9
        ),
        diameter_m=float(telescope.diameter_primary.to("m").value),
        fnum=float(telescope.f_num),
        jitter_sigma_mas=jitter_sigma_mas,
        oversample=3,  # internal supersampling of the fine grid (Airy path)
    )


def render_psf(sim, psf, oversample=11, stamp_npix=None, jitter_sigma_mas=None,
               wavelength_m=None, *, wavelength_nm=None):
    """Normalized PSF on a (stamp_npix*oversample)^2 fine grid, centered.

    `psf` is any wcc_etc PSFSource. `stamp_npix` defaults to default_stamp(psf, sim, ...).
    `wavelength_nm` [nm] overrides the sensor central wavelength (used only by PSFs
    with a wavelength model, see has_wavelength_model); `wavelength_m` is deprecated. A
    DefocusPSF is recentred on its flux centroid (see recenter_on_centroid).

    Usage: ``render_psf(sim, sim.default_psf, oversample=11)``.
    """
    wavelength_nm = _nm_or_deprecated_m(wavelength_nm, wavelength_m, "render_psf")
    if stamp_npix is None:
        stamp_npix = default_stamp(psf, sim, jitter_sigma_mas, wavelength_nm=wavelength_nm)
    if stamp_npix % 2 == 0:
        raise ValueError(f"stamp_npix must be odd, got {stamp_npix}")
    ctx = detector_context(sim, stamp_npix, oversample, jitter_sigma_mas,
                           wavelength_nm=wavelength_nm)
    out = psf.render(ctx)
    if isinstance(psf, DefocusPSF):
        out = recenter_on_centroid(out)
    return out


def render_oversampled_psf(
    sim, focus, oversample=11, stamp_npix=None, jitter_sigma_mas=None,
    wavelength_m=None, *, wavelength_nm=None,
):
    """Normalized PSF on a (stamp_npix*oversample)^2 fine grid, centered.

    `wavelength_nm` [nm] overrides the sensor central wavelength (Airy path only;
    DefocusPSF is a fixed Huygens image and ignores wavelength); `wavelength_m` is
    deprecated. Defocus
    PSFs are recentred on their flux centroid (see recenter_on_centroid).
    The focus route of render_psf, kept for wcc_phot and older callers.
    """
    wavelength_nm = _nm_or_deprecated_m(wavelength_nm, wavelength_m, "render_oversampled_psf")
    return render_psf(
        sim, make_psf_source(focus), oversample=oversample, stamp_npix=stamp_npix,
        jitter_sigma_mas=jitter_sigma_mas, wavelength_nm=wavelength_nm,
    )
