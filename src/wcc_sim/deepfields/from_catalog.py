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

Catalogs and profiles so far: the DESI Legacy Surveys Tractor catalog as
:class:`wcc_sim.SersicComponent` (:func:`tractor_to_sersic`). HST catalogs of
the CANDELS fields (e.g. GALFIT Sersic fits) and GalSim profiles
(:class:`wcc_sim.GalSimComponent`) belong here too.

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


def tractor_to_sersic(table, frame, sensorfilter, template="G2V", max_mag=None):
    """One :class:`wcc_sim.SersicComponent` per resolved Tractor source, and a truth table.

    `frame` is a :func:`wcc_sim.detector_frame` (its WCS orients the
    profiles); `max_mag` drops sources fainter than this AB magnitude in the
    WCC band.
    """
    from wcc_sim import SersicComponent
    from wcc_sim.starflux import REF_MAG, rate_for_ab, rate_for_spt

    if len(table) == 0:
        return [], Table()
    types = np.char.strip(np.asarray(table["type"]).astype(str))
    r_eff = np.asarray(table["shape_r"], dtype=float)
    m_ab = ab_mag_in_band(table, sensorfilter)
    keep = np.isin(types, list(TYPE_TO_N)) & np.isfinite(r_eff) & (r_eff > 0.0) & np.isfinite(m_ab)
    if max_mag is not None:
        keep &= m_ab <= max_mag
    t, types, r_eff, m_ab = table[keep], types[keep], r_eff[keep], m_ab[keep]

    e1, e2 = np.asarray(t["shape_e1"], dtype=float), np.asarray(t["shape_e2"], dtype=float)
    e = np.hypot(e1, e2)
    ellip = np.clip(1.0 - (1.0 - e) / (1.0 + e), 0.0, MAX_ELLIP)
    pa_sky = (0.5 * np.degrees(np.arctan2(e2, e1))) % 180.0
    ra, dec = np.asarray(t["ra"], dtype=float), np.asarray(t["dec"], dtype=float)
    pa_pix = pixel_position_angle(frame, ra, dec, pa_sky)
    n = np.array([np.nan if TYPE_TO_N[ty] is None else TYPE_TO_N[ty] for ty in types])
    fitted = np.isnan(n)
    n[fitted] = np.asarray(t["sersic"], dtype=float)[fitted]
    n = np.clip(n, *N_RANGE)

    # the same e-/s as an AB-flat source of m_ab, as the Gaia-G Vega magnitude
    # SersicComponent takes for this template
    rate_spt = rate_for_spt(template, sensorfilter)
    g_equiv = REF_MAG - 2.5 * np.log10(np.array([rate_for_ab(m, sensorfilter) for m in m_ab]) / rate_spt)

    comps = [SersicComponent(ra=float(ra[i]), dec=float(dec[i]), n=float(n[i]), r_eff_arcsec=float(r_eff[i]),
                             ellip=float(ellip[i]), pa_deg=float(pa_pix[i]), total_mag=float(g_equiv[i]),
                             template=template)
             for i in range(len(t))]
    truth = Table({"ra": ra, "dec": dec, "type": types, "n": n, "r_eff_arcsec": r_eff, "ellip": ellip,
                   "pa_sky_deg": pa_sky, "pa_pix_deg": pa_pix, "mag_ab_band": m_ab, "total_mag_G": g_equiv})
    return comps, truth
