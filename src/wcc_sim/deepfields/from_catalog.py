"""Route 2: a deep field from a catalog of sources, each drawn as a model profile.

Every source of an existing catalog becomes an analytic component at its
measured position, size, shape and brightness. Unlike route 1
(:mod:`wcc_sim.deepfields.from_image`), the mock has no input noise and no
input resolution limit, any WCC band can be given its own brightness, and
sources can be added, removed or changed; but each galaxy is a smooth
profile however clumpy it really is, and nothing below the catalog's depth is
there.

    from wcc_sim.deepfields import desi, from_catalog
    tractor = desi.fetch_tractor(ra, dec, half_diagonal + desi.QUERY_MARGIN_ARCSEC)
    comps, truth = from_catalog.tractor_to_sersic(tractor, frame, "zwo:r")   # SersicComponents

Any catalog with positions, Sersic index, half-light radius, ellipticity,
position angle and an AB magnitude in the WCC band becomes
:class:`wcc_sim.SersicComponent` profiles through :func:`sersic_components`.
Catalogs so far: the DESI Legacy Surveys Tractor catalog, with fitted Sersic
profiles (:func:`tractor_to_sersic`), and the 3D-HST catalog of the CANDELS
fields, with SExtractor shapes from the HST near-infrared images
(:func:`threedhst_to_sersic`). Sersic fits of HST galaxies (e.g. the van der
Wel et al. GALFIT catalogs) and GalSim profiles (:class:`wcc_sim.GalSimComponent`)
would also belong here.

Tractor columns -> ``SersicComponent``:

    type EXP / REX -> n = 1,  DEV -> n = 4,  SER -> n = ``sersic``
    shape_r        -> r_eff_arcsec (half-light radius)
    shape_e1/e2    -> ellip = 1 - q with q = (1 - e) / (1 + e), e = |(e1, e2)|;
                      position angle (E of N) = 0.5 * atan2(e2, e1), checked against
                      LS-DR10 cutout moments for 30 COSMOS galaxies (median |dPA| = 0.8 deg),
                      then carried onto the detector through the frame WCS
    flux_g/r/z     -> AB magnitude in the WCC band -> the Gaia-G-equivalent ``total_mag``
                      that gives the same e-/s through ``template``

Tractor limits: ``PSF`` rows are dropped (also faint compact galaxies and
quasars that Gaia does not list), and nothing is fainter than the Tractor
depth (r ~ 23.5-24).
"""

import numpy as np
from astropy.table import Table

#: Tractor ``type`` -> Sersic index; None means "use the fitted ``sersic`` column".
TYPE_TO_N = {"EXP": 1.0, "REX": 1.0, "DEV": 4.0, "SER": None}

#: Largest ellipticity passed on (a thin edge-on disk, q = 0.05), and the Sersic index range.
MAX_ELLIP = 0.95
N_RANGE = (0.3, 6.2)

#: Tractor (Legacy Surveys) bands for each WCC filter. ``zwo:i`` has no band of
#: its own (DR10 has i only in the south), so it takes the geometric mean of r
#: and z, whose pivots (623, 913 nm) bracket it roughly symmetrically.
BAND_FLUXES = {
    "zwo:g": ("flux_g",),
    "zwo:r": ("flux_r",),
    "zwo:i": ("flux_r", "flux_z"),
    "zwo:z": ("flux_z",),
}


def ab_mag_in_band(table, sensorfilter):
    """AB magnitude of each Tractor row in a WCC band (observed, i.e. with Milky Way dust).

    Tractor fluxes are nanomaggies (AB = 22.5 - 2.5 log10 f) and are *not*
    corrected for Galactic extinction, which is what the telescope sees, so
    ``mw_transmission`` is left alone. Non-positive fluxes give ``inf``.
    """
    if sensorfilter not in BAND_FLUXES:
        raise ValueError(f"no Legacy Surveys band mapping for {sensorfilter!r}; "
                         f"supported: {sorted(BAND_FLUXES)}")
    cols = BAND_FLUXES[sensorfilter]
    flux = np.ones(len(table))
    for col in cols:
        flux = flux * np.clip(np.asarray(table[col], dtype=float), 0.0, None)
    flux = flux ** (1.0 / len(cols))
    with np.errstate(divide="ignore"):
        return np.where(flux > 0.0, 22.5 - 2.5 * np.log10(flux), np.inf)


def pixel_position_angle(frame, ra, dec, pa_east_of_north):
    """Major-axis angle CCW from the detector +x axis [deg], from a sky position angle (E of N).

    Steps 1 arcsec along the sky position angle and reads the displacement in
    detector pixels, so any detector rotation is handled by the frame's WCS.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    here = SkyCoord(ra * u.deg, dec * u.deg)
    there = here.directional_offset_by(pa_east_of_north * u.deg, 1.0 * u.arcsec)
    x0, y0 = frame.wcs.world_to_pixel(here)
    x1, y1 = frame.wcs.world_to_pixel(there)
    return np.degrees(np.arctan2(np.asarray(y1) - y0, np.asarray(x1) - x0)) % 180.0


def sersic_components(table, frame, sensorfilter, mag_column, template="G2V", max_mag=None):
    """One :class:`wcc_sim.SersicComponent` per catalog row, and a truth table.

    `table` has columns ``ra dec n r_eff_arcsec ellip pa_sky_deg`` (position
    angle of the major axis, degrees east of north) and `mag_column`, the AB
    magnitude in the WCC band `sensorfilter`. `frame` is a
    :func:`wcc_sim.detector_frame` (its WCS orients the profiles); `max_mag`
    drops rows fainter than this. Rows without a finite size or magnitude are
    dropped; n and the ellipticity are kept within :data:`N_RANGE` and
    :data:`MAX_ELLIP`.
    """
    from wcc_sim import SersicComponent
    from wcc_sim.starflux import REF_MAG, rate_for_ab, rate_for_spt

    if len(table) == 0:
        return [], Table()
    m_ab = np.asarray(table[mag_column], dtype=float)
    r_eff = np.asarray(table["r_eff_arcsec"], dtype=float)
    keep = np.isfinite(m_ab) & np.isfinite(r_eff) & (r_eff > 0.0)
    if max_mag is not None:
        keep &= m_ab <= max_mag
    t, m_ab, r_eff = table[keep], m_ab[keep], r_eff[keep]
    ra, dec = np.asarray(t["ra"], dtype=float), np.asarray(t["dec"], dtype=float)
    n = np.clip(np.asarray(t["n"], dtype=float), *N_RANGE)
    ellip = np.clip(np.asarray(t["ellip"], dtype=float), 0.0, MAX_ELLIP)
    pa_sky = np.asarray(t["pa_sky_deg"], dtype=float) % 180.0
    pa_pix = pixel_position_angle(frame, ra, dec, pa_sky)

    # the same e-/s as an AB-flat source of m_ab, as the Gaia-G Vega magnitude
    # SersicComponent takes for this template
    rate_spt = rate_for_spt(template, sensorfilter)
    g_equiv = REF_MAG - 2.5 * np.log10(np.array([rate_for_ab(m, sensorfilter) for m in m_ab]) / rate_spt)

    comps = [SersicComponent(ra=float(ra[i]), dec=float(dec[i]), n=float(n[i]), r_eff_arcsec=float(r_eff[i]),
                             ellip=float(ellip[i]), pa_deg=float(pa_pix[i]), total_mag=float(g_equiv[i]),
                             template=template)
             for i in range(len(t))]
    truth = Table({"ra": ra, "dec": dec, "n": n, "r_eff_arcsec": r_eff, "ellip": ellip, "pa_sky_deg": pa_sky,
                   "pa_pix_deg": pa_pix, "mag_ab_band": m_ab, "total_mag_G": g_equiv})
    for col in ("type",):
        if col in t.colnames:
            truth[col] = t[col]
    return comps, truth


def tractor_to_sersic(table, frame, sensorfilter, template="G2V", max_mag=None):
    """One :class:`wcc_sim.SersicComponent` per resolved Tractor source, and a truth table.

    The Tractor columns are mapped as in the module docstring, then passed to
    :func:`sersic_components`; ``PSF`` rows are dropped.
    """
    if len(table) == 0:
        return [], Table()
    types = np.char.strip(np.asarray(table["type"]).astype(str))
    t = table[np.isin(types, list(TYPE_TO_N))]
    types = types[np.isin(types, list(TYPE_TO_N))]
    e1, e2 = np.asarray(t["shape_e1"], dtype=float), np.asarray(t["shape_e2"], dtype=float)
    e = np.hypot(e1, e2)
    n = np.array([np.nan if TYPE_TO_N[ty] is None else TYPE_TO_N[ty] for ty in types])
    fitted = np.isnan(n)
    n[fitted] = np.asarray(t["sersic"], dtype=float)[fitted]
    cat = Table({"ra": t["ra"], "dec": t["dec"], "type": types, "n": n,
                 "r_eff_arcsec": np.asarray(t["shape_r"], dtype=float),
                 "ellip": 1.0 - (1.0 - e) / (1.0 + e), "pa_sky_deg": 0.5 * np.degrees(np.arctan2(e2, e1)),
                 "mag": ab_mag_in_band(t, sensorfilter)})
    return sersic_components(cat, frame, sensorfilter, "mag", template=template, max_mag=max_mag)


#: 3D-HST total-flux column for each WCC filter: the closest ACS band (F775W where a field has no F814W).
THREEDHST_FLUX = {"zwo:g": ("f_f435w",), "zwo:r": ("f_f606w",), "zwo:i": ("f_f814w", "f_f775w"),
                  "zwo:z": ("f_f850lp",)}


def threedhst_to_sersic(table, frame, sensorfilter, n=1.0, template="G2V", max_mag=None):
    """One :class:`wcc_sim.SersicComponent` per galaxy of the 3D-HST catalog, and a truth table.

    `table` is :func:`wcc_sim.deepfields.hst.fetch_3dhst`. The catalog has no
    Sersic fits, so every galaxy gets index `n` (exponential disks by
    default); the half-light radius (``flux_radius``), the axis ratio
    (``b_image / a_image``) and the orientation are SExtractor's, measured on
    the WFC3 near-infrared detection image (whose ~0.18" PSF they include),
    and the brightness is the total flux in the ACS band closest to the WCC
    filter (:data:`THREEDHST_FLUX`). Stars (``star_flag`` = 1) and rows with
    bad photometry (``use_phot`` = 0) are dropped. The position angle is
    90 - ``theta_j2000``: checked against moments of the GOODS-N F606W image
    for 54 elongated galaxies (median difference 1.8 deg).
    """
    from wcc_sim.deepfields.hst import THREEDHST_PIXEL_ARCSEC

    if sensorfilter not in THREEDHST_FLUX:
        raise ValueError(f"no 3D-HST band for {sensorfilter!r}; supported: {sorted(THREEDHST_FLUX)}")
    col = next((c for c in THREEDHST_FLUX[sensorfilter] if c in table.colnames), None)
    if col is None:
        raise ValueError(f"the catalog has none of {THREEDHST_FLUX[sensorfilter]} for {sensorfilter}")
    t = table[(np.asarray(table["use_phot"]) == 1) & (np.asarray(table["star_flag"]) != 1)]
    flux = np.asarray(t[col], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(flux > 0, 25.0 - 2.5 * np.log10(flux), np.nan)
    a, b = np.asarray(t["a_image"], dtype=float), np.asarray(t["b_image"], dtype=float)
    cat = Table({"ra": t["ra"], "dec": t["dec"], "n": np.full(len(t), float(n)),
                 "r_eff_arcsec": np.asarray(t["flux_radius"], dtype=float) * THREEDHST_PIXEL_ARCSEC,
                 "ellip": 1.0 - b / a, "pa_sky_deg": 90.0 - np.asarray(t["theta_j2000"], dtype=float), "mag": mag})
    return sersic_components(cat, frame, sensorfilter, "mag", template=template, max_mag=max_mag)
