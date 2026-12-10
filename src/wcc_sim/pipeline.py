"""End-to-end WCC field simulation: Gaia -> rates -> PSF -> image -> FITS."""

import secrets
import warnings
from dataclasses import dataclass, field

import numpy as np
from astropy import units as u
from astropy.table import Table
from astropy.wcs import WCS

from .catalog import query_gaia
from .chromatic import effective_psf_for_spt, effective_wavelength_nm_for_spt
from .detectors import (DetectorFrame, get_geometry, make_base_simulation,
                        saturation_level_e)
from .extended import render_extended
from .fitswriter import build_hdulist
from .psf import (
    default_stamp, has_wavelength_model, psf_focus, psf_key, render_psf, resolve_psf,
    unit_weights,
)
from .render import (
    add_noise_and_digitize,
    bin_oversampled,
    render_scene,
    star_saturated,
)
from .scatter import halo_for_sensorfilter
from .starflux import (color_fallback, column_floats, rates_for_catalog,
                       sky_and_dark_rates)
from .wings import CombinedWing, fit_wing_model


def _core_wing(wing):
    """The diffraction term of a wing model, whether or not scatter is on."""
    return getattr(wing, "core", wing)


@dataclass
class SimulatedField:
    image_adu: np.ndarray
    image_e: np.ndarray
    image_clean: np.ndarray
    saturation_mask: np.ndarray
    wcs: WCS
    catalog: Table
    params: dict = field(default_factory=dict)
    #: PSF ingredients kept for diagnostics (see wcc_sim.psfreport); not
    #: written to FITS.
    models: dict = field(default_factory=dict, repr=False)
    #: extended components (WCCObservation.components_table), written as the
    #: COMP extension; None for simulate_field.
    components: Table | None = field(default=None, repr=False)

    def to_hdulist(self, write_clean=True):
        return build_hdulist(
            self.image_adu,
            self.saturation_mask,
            self.catalog,
            self.wcs,
            self.params,
            image_clean=self.image_clean if write_clean else None,
            components=self.components,
        )

    def write(self, path, write_clean=True):
        self.to_hdulist(write_clean=write_clean).writeto(path, overwrite=True)

    # -- plots: thin wrappers over wcc_sim.plotting / wcc_sim.psfreport ----- #

    def plot(self, ax=None, which="adu", catalog=False, satmask=False, **kw):
        """The image with an asinh stretch (:func:`wcc_sim.plotting.plot_image`).

        ``which`` is ``"adu"``, ``"e"`` or ``"clean"``; ``catalog=True``
        circles the in-image stars and ``satmask=True`` outlines the
        saturated pixels. Returns the axes.
        """
        from .plotting import plot_image
        from .psfreport import select_image

        return plot_image(
            select_image(self, which), ax=ax,
            catalog=self.catalog if catalog else None,
            satmask=self.saturation_mask if satmask else None, **kw,
        )

    def plot_cutout(self, ax=None, **kw):
        """Log-stretched cutout around a star (:func:`wcc_sim.psfreport.plot_cutout`)."""
        from .psfreport import plot_cutout

        return plot_cutout(self, ax=ax, **kw)

    def plot_psf_profile(self, ax=None, **kw):
        """Radial PSF profile, model terms and render (:func:`wcc_sim.psfreport.plot_psf_profile`)."""
        from .psfreport import plot_psf_profile

        return plot_psf_profile(self, ax=ax, **kw)

    def plot_satmask(self, ax=None):
        """The saturation mask (:func:`wcc_sim.psfreport.plot_satmask`)."""
        from .psfreport import plot_satmask

        return plot_satmask(self, ax=ax)

    def psf_report(self, path="wcc_sim_psf_report.pdf", **kw):
        """Write the one-page PSF report (:func:`wcc_sim.psfreport.make_psf_report`)."""
        from .psfreport import make_psf_report

        return make_psf_report(self, path, **kw)


def _validate_inputs(
    ra, dec, focus, exptime, n_reads, mag_limit, oversample, shape,
    scatter_fraction, wing_floor_sigma, catalog,
):
    """Reject bad inputs before the Gaia query or the ETC setup.

    Everything here otherwise fails deep inside numpy/astropy/synphot with an
    unrelated message, or is silently coerced (``focus=True`` is 1, an even
    ``oversample`` shifts every star by 1/(2*oversample) px, a non-positive
    ``wing_floor_sigma`` skips the wings while the core is still renormalised
    to leave room for them).
    """
    if not (np.isfinite(ra) and 0.0 <= ra < 360.0):
        raise ValueError(f"ra must be a finite value in [0, 360) deg, got {ra!r}")
    if not (np.isfinite(dec) and -90.0 <= dec <= 90.0):
        raise ValueError(f"dec must be a finite value in [-90, 90] deg, got {dec!r}")
    if isinstance(focus, bool) or (focus is not None and focus not in (0, 1, 2)):
        raise ValueError(f"focus must be 0, 1, or 2 (waves of defocus), got {focus!r}")
    if not (np.isfinite(exptime) and exptime > 0.0):
        raise ValueError(f"exptime must be a positive finite number of seconds, got {exptime!r}")
    if isinstance(n_reads, bool) or int(n_reads) != n_reads or n_reads < 1:
        raise ValueError(f"n_reads must be a positive integer, got {n_reads!r}")
    if catalog is None and not np.isfinite(mag_limit):
        raise ValueError(f"mag_limit must be finite, got {mag_limit!r}")
    if (
        isinstance(oversample, bool)
        or int(oversample) != oversample
        or oversample < 1
        or oversample % 2 == 0
    ):
        raise ValueError(
            f"oversample must be a positive odd integer (an even value puts the "
            f"PSF peak between fine pixels), got {oversample!r}"
        )
    if shape is not None:
        if len(shape) != 2 or any(int(n) != n or n < 1 for n in shape):
            raise ValueError(f"shape must be (ny, nx) with positive integers, got {shape!r}")
    if scatter_fraction is not None and not (
        np.isfinite(scatter_fraction) and 0.0 < scatter_fraction <= 1.0
    ):
        raise ValueError(
            f"scatter_fraction must be in (0, 1], got {scatter_fraction!r}"
        )
    if not (np.isfinite(wing_floor_sigma) and wing_floor_sigma > 0.0):
        raise ValueError(
            f"wing_floor_sigma must be > 0, got {wing_floor_sigma!r}: with no floor "
            "the wings and halo are not drawn but the core is still renormalised "
            "to leave room for them, so flux is lost"
        )


def _placed_catalog(catalog, wcs):
    """(catalog, xs, ys): rows that project onto the frame's tangent plane and have a G
    magnitude, with their pixel positions; the others are dropped with a warning."""
    xs = ys = np.array([])
    if len(catalog):
        xs, ys = wcs.world_to_pixel_values(
            np.asarray(catalog["ra"], dtype=float),
            np.asarray(catalog["dec"], dtype=float),
        )
        xs, ys = np.atleast_1d(xs), np.atleast_1d(ys)
        projected = np.isfinite(xs) & np.isfinite(ys)
        if not projected.all():
            # Non-finite coordinates, or a user-catalog star more than 90 deg
            # from the pointing: there is no tangent-plane position to draw.
            warnings.warn(
                f"dropping {int((~projected).sum())} catalog row(s) that do not "
                "project onto the tangent plane (non-finite coordinates or more "
                "than 90 deg from the pointing)",
                UserWarning,
            )
            catalog = catalog[projected]
            xs, ys = xs[projected], ys[projected]
    if len(catalog):
        has_g = np.isfinite(column_floats(catalog, "phot_g_mean_mag"))
        if not has_g.all():
            # A masked or NaN G has no count rate; it must not become a
            # NaN stamp or, worse, read the value under the mask.
            warnings.warn(
                f"dropping {int((~has_g).sum())} catalog row(s) without a "
                "G magnitude (masked or non-finite)",
                UserWarning,
            )
            catalog = catalog[has_g]
            xs, ys = xs[has_g], ys[has_g]
    return catalog, xs, ys


def simulate_field(
    ra,
    dec,
    sensorfilter="zwo:r",
    focus=None,
    exptime=90.0,
    n_reads=1,
    pa=0.0,
    jitter_sigma_mas=None,
    mag_limit=21.0,
    add_noise=True,
    seed=None,
    output=None,
    catalog=None,
    shape=None,
    stamp_npix=None,
    oversample=11,
    wings=True,
    wavelength_nm=None,
    scatter=True,
    scatter_fraction=None,
    cache_dir=None,
    write_clean=True,
    report=None,
    extended_sources=None,
    chromatic=False,
    wing_floor_sigma=0.1,
    gain_mode=None,
    offset_arcsec=(0.0, 0.0),
    psf=None,
):
    """Simulate one WCC detector image of the Gaia field at (ra, dec).

    Parameters mirror the design spec; `shape=(ny, nx)` overrides the full
    array (useful for quick looks and tests), `catalog=` bypasses the Gaia
    query with a pre-made Table. `wings=True` (default) extends bright-star
    PSFs beyond the finite stamp with an analytic power-law wing (see
    wcc_sim.wings) so truncation stays below 0.1 sigma of the background
    noise instead of printing square "postage stamp" edges.

    `wing_floor_sigma` sets how far out each star's wing and halo are drawn:
    to the radius where that star's surface brightness falls to this many
    sigma of the background noise. The default 0.1 keeps the truncation
    invisible in any single pixel, which is what it was chosen for -- but it
    is a *systematic* cut, so a statistic that averages many pixels sees it
    at sqrt(N) times that. Measuring a scattered-light background over ~1e5
    pixels needs ~0.01 or below, at which point the drawn radius grows and
    so does the render time. `params["wing_floor_e"]` reports the level in
    electrons and `psf_decomposition(...)["r_out_px"]` the radius it put on
    row 0; when that radius is smaller than the distance from the star to
    the far corner of the array, the corners of the frame have no starlight
    in them at all.

    `scatter=True` (default) adds the measured scattered-light halo from the
    FRED stray-light model (see wcc_sim.scatter) as a second additive PSF
    term, reaching ~37,000 px -- past the chip diagonal, so bright-star
    contamination of faint neighbours is modelled everywhere on the array.
    Beyond ~1000 px it exceeds the diffraction wing by an order of magnitude.
    `scatter_fraction` overrides the instrument-wide scattered fraction
    (default: FRED's ``F_FOCAL``, 7.13e-3; see wcc_sim.scatter). The halo is drawn by the wing machinery,
    so `wings=False` turns it off as well; `params["scatter"]` reports what
    actually ran.

    In focus, each star's Airy core is built at the effective wavelength of
    its spectral template through the band -- what wcc_etc does for the same
    star -- rather than at the filter pivot, which is ~130 nm too blue for an
    M dwarf in the broad band (23% too high a peak pixel). The per-star value
    is recorded in the CAT column `psf_wavelength_nm`. `wavelength_nm`
    overrides this for *every* star (PSF geometry only -- the synthetic
    photometry still uses the full bandpass, so electron rates are
    unchanged); use it to put the core at the 450 nm of the FRED stray-light
    run. Ignored for PSFs without a wavelength model (focus != 0: fixed
    Huygens images; see psf.has_wavelength_model). The
    field-level PSF (wing fit, extended-source kernels, PSF report) stays at
    the pivot or override wavelength, recorded in `PSFWAVE`.

    `report=path` writes a PDF+PNG showing the PSF's radial profile split
    into its Airy and scattered-light terms (see wcc_sim.psfreport).

    `extended_sources` (list of wcc_sim.extended.SersicComponent,
    GalSimComponent wrapping any galsim.GSObject, and/or ImageComponent
    reprojecting a calibrated image such as a PHANGS-HST mosaic) adds
    extended components, rendered at native resolution and
    FFT-convolved with the PSF before the noise model. `chromatic=True`
    replaces the central-wavelength PSF with spectrum-weighted effective
    PSFs — per spectral type for point sources and per (template, ebv)
    for extended components; it is a documented no-op for PSFs without a
    wavelength model (e.g. the defocus PSF, focus != 0).

    `psf` is the PSF: any wcc_etc PSFSource (AiryPSF, DefocusPSF, CustomPSF,
    ...), mutually exclusive with `focus` (0, 1 or 2 waves of defocus; to be
    dropped in a later release). Without either, the sensorfilter's own PSF
    (`sim.default_psf`: Airy, or the Huygens defocus PSF of a defocused
    sensor). The stamp size defaults to psf.default_stamp (the PSF's
    default_stamp_px, else 129/257), and
    `params["focus"]` (FOCUS) is derived from the PSF (psf.psf_focus);
    `params["psf_source"]` (PSFSRC) is its class and `params["psf_key"]`
    (PSFKEY) its identity (psf.psf_key). `params["chromatic"]` (CHROMPSF) is
    True only if spectrum-weighted PSFs were applied (chromatic=True and a PSF
    with a wavelength model).

    `gain_mode` picks the readout gain for detectors that have several. The
    qCMOS defaults to its 32x photon-number-resolving mode, whose 12-bit ADC
    clips at 552 e- per frame, 15x below the 7500 e- well; `gain_mode="low"`
    (1x) lets the well clip first. The ceiling that applied is recorded as
    `params["saturation_e"]` (header SATLEVEL) and the mode as GAINMODE.

    `offset_arcsec=(dRA, dDec)` moves the pointing away from (ra, dec) on the
    sky before `pa` rotates the detector (DetectorFrame.from_sensor, the same
    convention as simulate_image), e.g. for dithers. The Gaia query and
    params["ra"/"dec"] then use the offset pointing; (ra, dec) and the offset
    are recorded as CEN_RA/CEN_DEC and OFFSRA/OFFSDEC. The default (0, 0) gives
    exactly the field at (ra, dec), as before.
    """
    _validate_inputs(
        ra, dec, focus, exptime, n_reads, mag_limit, oversample, shape,
        scatter_fraction, wing_floor_sigma, catalog,
    )
    if (len(offset_arcsec) != 2
            or not all(np.isfinite(float(v)) for v in offset_arcsec)):
        raise ValueError(f"offset_arcsec must be (dRA, dDec) in arcsec, got {offset_arcsec!r}")
    offset = (float(offset_arcsec[0]), float(offset_arcsec[1]))
    sim = make_base_simulation(sensorfilter, gain_mode=gain_mode)
    geom = get_geometry(sensorfilter, sim=sim)
    psf = resolve_psf(sim, focus, psf, sensorfilter=sensorfilter)
    focus = psf_focus(psf)
    frame = DetectorFrame.from_sensor(sensorfilter, (ra, dec), offset_arcsec=offset, pa=pa,
                                      shape=shape)
    centre = (float(ra), float(dec))
    ra, dec = frame.pointing                 # the detector centre from here on
    wcs, shape = frame.wcs, frame.shape
    ny, nx = shape

    half_diag_arcsec = (
        0.5 * np.hypot(nx, ny) * geom.plate_scale_mas / 1000.0
    )
    radius_arcsec = half_diag_arcsec + 10.0
    queried = catalog is None
    if queried:
        catalog = query_gaia(
            ra, dec, radius_arcsec, mag_limit=mag_limit, cache_dir=cache_dir
        )
    catalog = catalog.copy()

    catalog, xs, ys = _placed_catalog(catalog, wcs)
    if len(catalog):
        rates, spts = rates_for_catalog(catalog, sensorfilter)
        fallback = color_fallback(catalog)
    else:
        rates = np.array([])
        spts = np.array([], dtype=str)
        fallback = np.array([], dtype=bool)

    n_stamp = (stamp_npix if stamp_npix is not None else default_stamp(
        psf, sim, jitter_sigma_mas, wavelength_nm=wavelength_nm))
    psf_os = render_psf(
        sim,
        psf,
        oversample=oversample,
        stamp_npix=n_stamp,
        jitter_sigma_mas=jitter_sigma_mas,
        wavelength_nm=wavelength_nm,
    )
    psf_wavelength_nm = (
        float(sim.sensor.wavelength.to("nm").value)
        if wavelength_nm is None
        else float(wavelength_nm)
    )

    sky, dark = sky_and_dark_rates(sim)
    wing = None
    wing_floor_e = None
    halo = None
    scatter_active = bool(scatter) and bool(wings)
    if scatter_active:
        halo = halo_for_sensorfilter(
            sensorfilter, frac_total=scatter_fraction, sim=sim
        )
    if wings:
        wing = fit_wing_model(bin_oversampled(psf_os, oversample))
        if halo is not None:
            wing = CombinedWing(core=wing, halo=halo)
        read_noise = float(sim.sensor.read_noise.value)
        sigma_floor = np.sqrt(
            (sky + dark) * exptime + max(int(n_reads), 1) * read_noise**2
        )
        wing_floor_e = float(wing_floor_sigma) * sigma_floor

    chromatic_active = bool(chromatic) and has_wavelength_model(psf)
    # Per-template PSFs in focus: spectrum-weighted (7 nodes) when chromatic,
    # otherwise monochromatic at each template's effective wavelength. An
    # explicit wavelength_nm pins every star to one PSF instead.
    per_spt = (has_wavelength_model(psf) and len(catalog) > 0
               and (chromatic_active or wavelength_nm is None))
    n_nodes = 7 if chromatic_active else 1
    star_wavelength_nm = np.full(len(catalog), psf_wavelength_nm, dtype=float)

    def _wing_for(psf):
        if not wings:
            return None
        core = fit_wing_model(bin_oversampled(psf, oversample))
        return core if halo is None else CombinedWing(core=core, halo=halo)

    # one term (0, psf, 1.0, 1.0) for a plain PSF; members j of a position-dependent PSF
    members = frame.psf_members(psf, ys, xs)

    def _stars(sel, psf_j_os, wing_j, wy, wx):
        """render_scene for the stars `sel`; fluxes and wing floor scaled by the member's
        weight, so that each member's wing ends where the star's whole wing reaches the floor."""
        flux = rates[sel] * exptime
        floor = wing_floor_e
        if not unit_weights(wy, wx):
            w = (np.asarray(wy, dtype=float) * np.asarray(wx, dtype=float))[sel]
            flux = flux * w
            floor = None if floor is None else floor * w
        return render_scene(shape, xs[sel], ys[sel], flux, psf_j_os, oversample,
                            wing=wing_j, floor_e=floor)

    if per_spt:
        image_sources = np.zeros(shape, dtype=np.float32)
        for spt in np.unique(spts):
            sel = spts == spt
            star_wavelength_nm[sel] = effective_wavelength_nm_for_spt(sensorfilter, str(spt))
            for _, psf_j, wy, wx in members:      # field outside, colour inside
                psf_spt = effective_psf_for_spt(
                    sim, sensorfilter, spt, 0.0, psf_j, oversample,
                    stamp_npix=n_stamp, jitter_sigma_mas=jitter_sigma_mas,
                    n_nodes=n_nodes,
                )
                image_sources += _stars(sel, psf_spt, _wing_for(psf_spt), wy, wx)
    else:
        image_sources = None
        every = slice(None)
        for _, psf_j, wy, wx in members:
            if psf_j is psf:
                psf_j_os, wing_j = psf_os, wing
            else:
                psf_j_os = render_psf(sim, psf_j, oversample=oversample, stamp_npix=n_stamp,
                                      jitter_sigma_mas=jitter_sigma_mas,
                                      wavelength_nm=wavelength_nm)
                wing_j = _wing_for(psf_j_os)
            part = _stars(every, psf_j_os, wing_j, wy, wx)
            image_sources = part if image_sources is None else image_sources + part
        if image_sources is None:                 # no member has weight (no stars)
            image_sources = np.zeros(shape, dtype=np.float32)

    if extended_sources:
        kernels = {}
        for comp in extended_sources:
            key = (comp.template, float(comp.ebv))
            if key in kernels:
                continue
            if chromatic_active:
                psf_ext = effective_psf_for_spt(
                    sim, sensorfilter, comp.template, comp.ebv, psf,
                    oversample, stamp_npix=n_stamp,
                    jitter_sigma_mas=jitter_sigma_mas,
                )
            else:
                psf_ext = psf_os
            kernels[key] = bin_oversampled(psf_ext, oversample)
        image_sources += render_extended(
            extended_sources, wcs, shape, geom.plate_scale_mas,
            sensorfilter, kernels, wing=wing,
        ) * np.float32(exptime)

    if seed is None:
        # draw one and record it, so an unseeded run can still be repeated
        seed = secrets.randbits(32)
    rng = np.random.default_rng(seed)
    out = add_noise_and_digitize(
        image_sources, sim, exptime, n_reads, rng, add_noise=add_noise
    )

    catalog["x"] = np.asarray(xs, dtype=float)
    catalog["y"] = np.asarray(ys, dtype=float)
    catalog["spt"] = spts
    catalog["spt_fallback"] = np.asarray(fallback, dtype=bool)
    catalog["rate_e_s"] = np.asarray(rates, dtype=float)
    catalog["psf_wavelength_nm"] = star_wavelength_nm
    in_image = (
        (catalog["x"] > -0.5) & (catalog["x"] < nx - 0.5)
        & (catalog["y"] > -0.5) & (catalog["y"] < ny - 0.5)
        if len(catalog)
        else np.array([], dtype=bool)
    )
    catalog["in_image"] = np.asarray(in_image, dtype=bool)
    saturated = np.zeros(len(catalog), dtype=bool)
    for i in np.flatnonzero(np.asarray(in_image, dtype=bool)):
        saturated[i] = star_saturated(
            out["satmask"], catalog["x"][i], catalog["y"][i]
        )
    catalog["saturated"] = saturated

    params = {
        "ra": float(ra),
        "dec": float(dec),
        "pa": float(pa),
        "sensorfilter": sensorfilter,
        "focus": int(focus),
        "psf_source": type(psf).__name__,
        "psf_key": psf_key(psf),
        "exptime": float(exptime),
        "n_reads": int(n_reads),
        "jitter_sigma_mas": (
            float(jitter_sigma_mas)
            if jitter_sigma_mas is not None
            else float(sim.telescope.jitter_sigma.to("mas").value)
        ),
        # the Gaia limit only applies when the catalog came from Gaia
        "mag_limit": float(mag_limit) if queried else None,
        "seed": seed,
        "gaia_radius_arcsec": float(radius_arcsec),
        "n_sources": int(len(catalog)),
        "nx": int(nx),
        "ny": int(ny),
        "n_pixels": int(nx) * int(ny),
        "stamp_npix": int(n_stamp),
        "oversample": int(oversample),
        "add_noise": bool(add_noise),
        "pixel_size_um": float(geom.pixel_size_um),
        "plate_scale_mas": float(geom.plate_scale_mas),
        "gain": float(sim.sensor.gain.to(u.electron / u.ct).value),
        "bias": float(sim.sensor.bias_level.to(u.ct).value),
        "gain_mode": gain_mode,
        "saturation_e": float(saturation_level_e(sim.sensor)),
        "read_noise": float(sim.sensor.read_noise.value),
        "dark_e_s": dark,
        "sky_e_s": sky,
        "wings": bool(wings),
        "scatter": scatter_active,
        "scatter_fraction": (
            float(halo.frac_total) if halo is not None else None
        ),
        "scatter_norm": halo.meta.get("SCATNORM") if halo is not None else None,
        "scatter_file": (
            str(halo.meta.get("SCATFILE")) if halo is not None else None
        ),
        "scatter_reach_px": (
            float(halo.r_px[-1]) if halo is not None else None
        ),
        "wing_alpha": float(_core_wing(wing).alpha) if wing is not None else None,
        "wing_c": float(_core_wing(wing).c) if wing is not None else None,
        "wing_floor_e": (
            float(wing_floor_e) if wing_floor_e is not None else None
        ),
        "wing_floor_sigma": float(wing_floor_sigma),
        "well_depth": (
            float(sim.sensor.meta["well_depth"])
            if sim.sensor.meta.get("well_depth") is not None
            else None
        ),
        "chromatic": chromatic_active,   # the mode that ran, not the request
        "n_extended": len(extended_sources) if extended_sources else 0,
        "wavelength_nm": psf_wavelength_nm,
    }
    if offset != (0.0, 0.0):   # only then: unchanged cards for the default pointing
        params.update(centre_ra=centre[0], centre_dec=centre[1],
                      offset_ra_arcsec=offset[0], offset_dec_arcsec=offset[1])
    params.update(frame.subarray_params())

    result = SimulatedField(
        image_adu=out["image_adu"],
        image_e=out["image_e"],
        image_clean=out["image_clean"],
        saturation_mask=out["satmask"],
        wcs=wcs,
        catalog=catalog,
        params=params,
        models={
            "wing": wing,
            "halo": halo,
            "stamp": bin_oversampled(psf_os, oversample),
            "stamp_npix": int(n_stamp),
            "wing_floor_e": wing_floor_e,
            "sky_dark_e": (sky + dark) * exptime,
            "pixel_size_um": geom.pixel_size_um,
            "diameter_m": float(sim.telescope.diameter_primary.to("m").value),
            "f_num": float(sim.telescope.f_num),
        },
    )
    if output is not None:
        result.write(output, write_clean=write_clean)
    if report is not None:
        from .psfreport import make_psf_report

        make_psf_report(result, report)
    return result
