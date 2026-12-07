"""Shared plumbing of wcc_sim.deepfields: the download cache, HTTP retries, sky boxes."""

import os
import time
from pathlib import Path

import numpy as np

#: Client-side timeout of one HTTP request [s].
TIMEOUT_S = 600


def cache_dir(cache_dir=None):
    """Directory of the downloaded survey data, created if needed.

    `cache_dir` if given, else ``$WCC_SIM_DEEPFIELDS_CACHE``, else
    ``~/.cache/wcc_sim/deepfields`` (next to the PHANGS cache of
    :mod:`wcc_sim.phangs`).
    """
    d = Path(cache_dir or os.environ.get("WCC_SIM_DEEPFIELDS_CACHE")
             or Path.home() / ".cache" / "wcc_sim" / "deepfields")
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_with_retry(url, headers=None, params=None, attempts=5, backoff_s=3.0, timeout=TIMEOUT_S, stream=False):
    """requests.get that retries connection errors, broken transfers, timeouts and HTTP 5xx.

    The archives sometimes refuse new connections for a few seconds or reset a
    long transfer; without a retry that ends a run. 4xx answers (a missing
    file) are returned, not retried. `stream=True` leaves the body unread until
    ``.content`` is used, so an unwanted answer can be closed unread.
    """
    import requests

    extra = {"stream": True} if stream else {}
    for k in range(attempts):
        last = k == attempts - 1
        try:
            r = requests.get(url, headers=headers, params=params, timeout=timeout, **extra)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if last:
                raise
        else:
            if r.status_code < 500 or last:
                return r
        time.sleep(backoff_s * (k + 1))


def sky_box(ra, dec, half_arcsec):
    """RA ranges and the Dec range of a box of half-width `half_arcsec` [deg].

    Returns ``([(ra_lo, ra_hi), ...], (dec_lo, dec_hi))``; the box is split in
    two RA ranges where it crosses RA = 0.
    """
    half = half_arcsec / 3600.0
    dra = half / max(np.cos(np.radians(min(abs(dec) + half, 89.0))), 1e-3)
    lo, hi = ra - dra, ra + dra
    if lo < 0.0:
        ranges = [(lo + 360.0, 360.0), (0.0, hi)]
    elif hi > 360.0:
        ranges = [(lo, 360.0), (0.0, hi - 360.0)]
    else:
        ranges = [(lo, hi)]
    return ranges, (dec - half, dec + half)


def match_catalog(ra, dec, table, max_sep_arcsec=1.0):
    """Nearest row of `table` (columns ``ra``, ``dec``) to each position.

    Returns ``(index, separation_arcsec)``; index is -1 beyond `max_sep_arcsec`.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    sky = SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg)
    cat = SkyCoord(np.asarray(table["ra"], dtype=float) * u.deg,
                   np.asarray(table["dec"], dtype=float) * u.deg)
    idx, sep, _ = sky.match_to_catalog_sky(cat)
    sep = sep.arcsec
    return np.where(sep <= max_sep_arcsec, idx, -1), sep
