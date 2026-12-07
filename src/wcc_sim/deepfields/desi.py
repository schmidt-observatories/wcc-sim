"""DESI data for WCC deep fields: ground-based imaging (the DESI Legacy Imaging Surveys), its Tractor
source catalog and, secondary, DESI spectra.

    from wcc_sim.deepfields import desi
    data, wcs = desi.fetch_cutout(189.19, 62.20, 60.0, band="r")      # nanomaggies per 0.262" pixel
    tractor = desi.fetch_tractor(189.19, 62.20, 40.0)                  # every source within 40" (box)

The imaging is the DESI Legacy Imaging Surveys (DR10 by default; g, r, z from
BASS and MzLS in the north, DECaLS/DECam in the south, about 1" seeing), the
survey that selected DESI's targets. Cutouts come from the legacysurvey.org
viewer, the Tractor catalog from NOIRLab Astro Data Lab (falling back to the
viewer). The spectra (:func:`galaxy_spectra`, :func:`spectrum`) are DESI DR1
fibre spectra from NOIRLab SPARCL and need ``pip install sparclclient``.
Everything is cached (:func:`wcc_sim.deepfields.cache_dir`).

This module only fetches data. The Tractor catalog becomes WCC sources in
:mod:`wcc_sim.deepfields.from_catalog`; the images are references to compare
a simulated frame with (:mod:`wcc_sim.deepfields.images`).
"""

import gzip
import io

import numpy as np
from astropy.table import Table, vstack

from ._common import cache_dir as _cache_dir
from ._common import get_with_retry, sky_box

#: Native pixel scale of the Legacy Surveys images [arcsec].
PIXEL_ARCSEC = 0.262

CUTOUT_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
TAP_URL = "https://datalab.noirlab.edu/tap"
#: Viewer catalog service: a second route to the Tractor rows when Data Lab is down.
VIEWER_CAT_URL = "https://www.legacysurvey.org/viewer/{layer}/cat.fits"

TRACTOR_COLUMNS = ["ra", "dec", "type", "shape_r", "shape_e1", "shape_e2", "sersic",
                   "flux_g", "flux_r", "flux_z", "mw_transmission_r"]

#: Margin beyond a frame's half-diagonal so galaxies centred just off the frame
#: still contribute their outskirts [arcsec].
QUERY_MARGIN_ARCSEC = 20.0

# ---------------------------------------------------------------- imaging


def fetch_cutout(ra, dec, size_arcsec, band="r", layer="ls-dr10", pixscale=PIXEL_ARCSEC, cache_dir=None):
    """Square Legacy Surveys cutout centred on (ra, dec): ``(data, wcs)``.

    `data` is in nanomaggies per pixel of `pixscale` arcsec (divide by
    ``pixscale**2`` for :mod:`wcc_sim.deepfields.images`' surface brightness);
    the viewer resamples to `pixscale`, so keep the native 0.262" unless a
    coarser overview is wanted.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    npix = max(1, int(round(size_arcsec / pixscale)))
    path = _cache_dir(cache_dir) / f"ls_{layer}_{band}_{ra:.5f}_{dec:+.5f}_{npix}x{pixscale:.4f}.fits"
    if not path.exists():
        r = get_with_retry(CUTOUT_URL, timeout=120, params={
            "ra": ra, "dec": dec, "layer": layer, "pixscale": f"{pixscale:.5f}", "size": npix, "bands": band})
        r.raise_for_status()
        path.write_bytes(r.content)
    with fits.open(path) as hdul:
        data, header = hdul[0].data, hdul[0].header
        data = data[0] if data.ndim == 3 else data
        return np.asarray(data, dtype=float), WCS(header, naxis=2)


#: Legacy Surveys data release tree: the brick table, and each brick's list of contributing CCDs.
LS_DATA_URL = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/"
BRICKS_URL = LS_DATA_URL + "dr9/survey-bricks.fits.gz"


def imaging_region(ra, dec):
    """``"north"`` (BASS g, r and MzLS z: DR9, which DR10 keeps) or ``"south"`` (DECam: DR10) at (ra, dec).

    The split of the Legacy Surveys: north above Dec 32.375 in the north Galactic cap.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    b = SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg
    return "north" if (dec > 32.375 and b > 0) else "south"


def brick_name(ra, dec, cache_dir=None):
    """Name of the Legacy Surveys brick (0.25 deg on a side) that contains (ra, dec), e.g. ``"1893p622"``.

    Reads the survey's brick table (13 MB, downloaded once).
    """
    path = _cache_dir(cache_dir) / "survey-bricks.fits"
    if not path.exists():
        r = get_with_retry(BRICKS_URL)
        r.raise_for_status()
        raw = gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content
        bricks = Table.read(io.BytesIO(raw), format="fits")
        bricks.rename_columns(bricks.colnames, [c.lower() for c in bricks.colnames])
        bricks["brickname", "ra1", "ra2", "dec1", "dec2"].write(path)
    bricks = Table.read(path)
    inside = ((bricks["ra1"] <= ra) & (ra < bricks["ra2"]) & (bricks["dec1"] <= dec) & (dec < bricks["dec2"]))
    if not inside.any():
        raise ValueError(f"no Legacy Surveys brick contains ({ra}, {dec})")
    return str(bricks["brickname"][inside][0]).strip()


def exposure_time(ra, dec, band, cache_dir=None):
    """Total Legacy Surveys exposure [s] in `band` (g, r or z) at (ra, dec).

    The sum of the exposure times of the CCD images of the brick's coadd
    (``legacysurvey-<brick>-ccds.fits``) whose footprint contains the
    position: the depth of the DESI image there, the counterpart of
    :func:`wcc_sim.deepfields.hst.exposure_time`.
    """
    from astropy.wcs import WCS

    region = imaging_region(ra, dec)
    brick = brick_name(ra, dec, cache_dir=cache_dir)
    release = "dr9" if region == "north" else "dr10"
    path = _cache_dir(cache_dir) / f"ls_{release}_{region}_{brick}-ccds.fits"
    if not path.exists():
        r = get_with_retry(f"{LS_DATA_URL}{release}/{region}/coadd/{brick[:3]}/{brick}/legacysurvey-{brick}-ccds.fits")
        r.raise_for_status()
        path.write_bytes(r.content)
    total = 0.0
    for c in Table.read(path):
        if str(c["filter"]).strip() != band:
            continue
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [c["crval1"], c["crval2"]]
        w.wcs.crpix = [c["crpix1"], c["crpix2"]]
        w.wcs.cd = [[c["cd1_1"], c["cd1_2"]], [c["cd2_1"], c["cd2_2"]]]
        x, y = w.world_to_pixel_values(ra, dec)
        if -0.5 <= x < c["width"] - 0.5 and -0.5 <= y < c["height"] - 0.5:
            total += float(c["exptime"])
    return total


# ---------------------------------------------------------------- Tractor catalog


def _tractor_adql(table, ra, dec, radius_arcsec):
    """Box query (Data Lab's TAP rejects ADQL POINT/CIRCLE) on brick-primary sources."""
    ranges, (dec_lo, dec_hi) = sky_box(ra, dec, radius_arcsec)
    ra_clause = " OR ".join(f"ra BETWEEN {lo:.7f} AND {hi:.7f}" for lo, hi in ranges)
    return (f"SELECT {', '.join(TRACTOR_COLUMNS)} FROM {table} WHERE ({ra_clause}) "
            f"AND dec BETWEEN {dec_lo:.7f} AND {dec_hi:.7f} AND brick_primary = 1")


def _tractor_datalab(release, ra, dec, radius_arcsec, timeout):
    import pyvo
    import requests

    class TimeoutSession(requests.Session):
        # pyvo has no client-side timeout (run_sync's timeout= is a TAP parameter the
        # server ignores), so a hung gateway blocked a run for 10 minutes before a 504.
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", timeout)
            return super().request(*args, **kwargs)

    svc = pyvo.dal.TAPService(TAP_URL, session=TimeoutSession())
    result = svc.run_sync(_tractor_adql(f"{release}.tractor", ra, dec, radius_arcsec)).to_table()
    result["type"] = np.char.strip(np.asarray(result["type"]).astype(str))
    return result


def _tractor_viewer(release, ra, dec, radius_arcsec, timeout):
    """The same box from the viewer's cat.fits (brick-primary rows, same columns)."""
    ranges, (dec_lo, dec_hi) = sky_box(ra, dec, radius_arcsec)
    url = VIEWER_CAT_URL.format(layer=release.replace("_", "-"))
    parts = []
    for ra_lo, ra_hi in ranges:
        r = get_with_retry(url, timeout=timeout, attempts=2, params={
            "ralo": f"{ra_lo:.7f}", "rahi": f"{ra_hi:.7f}", "declo": f"{dec_lo:.7f}", "dechi": f"{dec_hi:.7f}"})
        r.raise_for_status()
        tab = Table.read(io.BytesIO(r.content), format="fits")
        if "brick_primary" in tab.colnames:
            tab = tab[np.asarray(tab["brick_primary"], dtype=bool)]
        out = Table()
        for col in TRACTOR_COLUMNS:
            out[col] = (np.char.strip(np.asarray(tab[col]).astype(str)) if col == "type"
                        else np.asarray(tab[col], dtype=float))
        parts.append(out)
    return vstack(parts) if len(parts) > 1 else parts[0]


def fetch_tractor(ra, dec, radius_arcsec, release="ls_dr10", source="auto", timeout=60.0, retries=1,
                  backoff_s=2.0, cache_dir=None):
    """Tractor rows within a box of half-width `radius_arcsec` around (ra, dec).

    `source` is ``"datalab"`` (NOIRLab Astro Data Lab TAP), ``"viewer"`` (the
    legacysurvey.org catalog service) or ``"auto"``: Data Lab, then the viewer
    if it fails (with a warning). Each attempt has a client-side `timeout` [s]
    and is retried `retries` times after `backoff_s` seconds;
    ``meta["source"]`` records which service answered.
    """
    import time
    import warnings

    path = _cache_dir(cache_dir) / f"tractor_{release}_{ra:.5f}_{dec:+.5f}_{radius_arcsec:.1f}.ecsv"
    if path.exists():
        return Table.read(path, format="ascii.ecsv")
    order = {"auto": ("datalab", "viewer"), "datalab": ("datalab",), "viewer": ("viewer",)}
    if source not in order:
        raise ValueError(f"source must be one of {sorted(order)}, got {source!r}")
    fetchers = {"datalab": _tractor_datalab, "viewer": _tractor_viewer}
    errors = []
    for name in order[source]:
        for attempt in range(1 + int(retries)):
            try:
                result = fetchers[name](release, ra, dec, radius_arcsec, timeout)
            except Exception as err:        # network, gateway, parsing: retry, then the next service
                errors.append(f"{name} (attempt {attempt + 1}): {type(err).__name__}: {str(err)[:150]}")
                if attempt < int(retries):
                    time.sleep(backoff_s)
                continue
            if errors:
                warnings.warn(f"Tractor catalog came from {name} after: " + "; ".join(errors), UserWarning)
            result.meta["source"] = name
            result.write(path, format="ascii.ecsv", overwrite=True)
            return result
    raise RuntimeError("could not fetch the Tractor catalog:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------- DESI spectra (secondary)


def _sparcl():
    try:
        from sparcl.client import SparclClient
    except ImportError as err:
        raise ImportError("DESI spectra need the NOIRLab SPARCL client: pip install sparclclient") from err
    return SparclClient()


def galaxy_spectra(ra, dec, radius_arcsec, data_release="DESI-DR1", spectypes=("GALAXY",), cache_dir=None):
    """DESI spectra within `radius_arcsec` of (ra, dec), as a table sorted by distance.

    Columns ``sparcl_id targetid ra dec redshift redshift_err spectype
    sep_arcsec``; a target observed more than once is listed once. Only where
    DESI has observed: GOODS-North is covered, GOODS-South (Dec -27.8) is not.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    names = ("sparcl_id", "targetid", "ra", "dec", "redshift", "redshift_err", "spectype")
    path = _cache_dir(cache_dir) / (f"desi_{data_release.lower()}_{'-'.join(spectypes).lower()}"
                                    f"_{ra:.5f}_{dec:+.5f}_{radius_arcsec:.1f}.ecsv")
    if path.exists():
        return Table.read(path, format="ascii.ecsv")
    ranges, (dec_lo, dec_hi) = sky_box(ra, dec, radius_arcsec)
    unique = {}
    for ra_lo, ra_hi in ranges:
        found = _sparcl().find(outfields=list(names), limit=5000, constraints={
            "data_release": [data_release], "ra": [ra_lo, ra_hi], "dec": [dec_lo, dec_hi]})
        for r in found.records:
            if r["spectype"] in spectypes:
                unique.setdefault(r["targetid"], r)
    if unique:
        table = Table(rows=[[r.get(n) for n in names] for r in unique.values()], names=names)
        table["sparcl_id"] = table["sparcl_id"].astype(str)
        table["sep_arcsec"] = SkyCoord(table["ra"] * u.deg, table["dec"] * u.deg).separation(
            SkyCoord(ra * u.deg, dec * u.deg)).arcsec
        table = table[table["sep_arcsec"] <= radius_arcsec]
        table.sort("sep_arcsec")
    else:
        table = Table(names=names + ("sep_arcsec",), dtype=[str, int, float, float, float, float, str, float])
    table.write(path, format="ascii.ecsv", overwrite=True)
    return table


def spectrum(sparcl_id, data_release="DESI-DR1", cache_dir=None):
    """One DESI spectrum: ``(wavelength [A], flux [1e-17 erg/cm2/s/A], ivar, model)``."""
    path = _cache_dir(cache_dir) / f"desi_{data_release.lower()}_spectrum_{sparcl_id}.fits"
    if not path.exists():
        out = _sparcl().retrieve(uuid_list=[str(sparcl_id)], include=["wavelength", "flux", "ivar", "model"],
                                 dataset_list=[data_release])
        if not out.records:
            raise ValueError(f"no DESI spectrum with sparcl_id {sparcl_id}")
        r = out.records[0]
        Table({k: np.asarray(r[k], float) for k in ("wavelength", "flux", "ivar", "model")}).write(path)
    t = Table.read(path)
    return tuple(np.asarray(t[k], float) for k in ("wavelength", "flux", "ivar", "model"))
