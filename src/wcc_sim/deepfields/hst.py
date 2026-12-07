"""HST cutouts of the CANDELS, UVCANDELS and GOODS deep fields, without downloading the mosaics.

    from wcc_sim.deepfields import hst
    data, wcs, zp_ab, header = hst.fetch_candels_cutout(189.19, 62.20, 52.0, 35.0, "f606w", field="goods-n")
    data, wcs, zp_ab, header = hst.fetch_goods_cutout(189.19, 62.20, 52.0, 35.0, "f435w", field="goods-n")
    data, wcs, zp_ab, header = hst.fetch_cutout(189.19, 62.20, 52.0, 35.0, "f435w", "goods-n")   # either survey
    t = hst.exposure_time("goods-n", "f606w", 189.19, 62.20, 52.0, 35.0)    # seconds, from the exposure map

The mosaics are 0.8-8 GB each, but a FITS image is one contiguous block of
rows, so the rows a cutout needs are read with one HTTP byte-range request
(:func:`cutout_from_url`) and sliced in memory. Each cutout is cached as a
small FITS file with a WCS (:func:`wcc_sim.deepfields.cache_dir`). Data are in
e-/s; ``zp_ab`` converts a pixel value v to AB magnitude as
``zp_ab - 2.5 log10(v)``.

**Which survey has which band.** :func:`fetch_cutout` picks the survey for a
field and band (:func:`survey_for`: CANDELS where it has the band, else GOODS);
:func:`mosaic_url` picks the instrument and the archive:

* CANDELS (:func:`fetch_candels_cutout`; MAST HLSP ``candels`` v1.0), fields
  ``cosmos``, ``uds``, ``egs``, ``goods-n``, ``goods-s``: ACS f606w f814w (30 mas)
  and WFC3 f125w f160w (60 mas) everywhere; in the GOODS fields also ACS f850lp
  and WFC3 f105w. CANDELS has no f435w in the GOODS fields.
* UVCANDELS (also :func:`fetch_candels_cutout`): ACS f435w in ``cosmos`` and
  ``egs``, over the central ~30% of the mosaic; no exposure map.
* GOODS v2.0 (:func:`fetch_goods_cutout`; Giavalisco et al. 2004), fields
  ``goods-n``, ``goods-s``: ACS f435w f606w f775w f850lp (30 mas) in 8192 x 8192
  tiles; no exposure map.

ACS bands come from ACS, the others from WFC3 (:func:`mosaic_url`). In EGS
and GOODS-N the 30 mas ACS mosaics and the 60 mas ones are separate files;
``acs_scale="60mas"`` selects the coarser one (a quarter of the data). The
transfer is rows x mosaic width x 4 bytes, not the cutout size (about 1 GB for
a 3' x 3' patch of GOODS-South, 64800 px wide); ``max_download_mb`` stops a
request above that. The EGS mosaic is rotated against north
(:func:`bounding_cutout_size`). A GOODS cutout must lie inside one 8192 x 8192
tile. The 3D-HST catalog (:func:`fetch_3dhst`) adds redshifts, stellar masses
and star formation rates for the GOODS fields.

This module only fetches data; :mod:`wcc_sim.deepfields.from_image` turns a
cutout into a WCC source.
"""

import functools
import io
import re
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from ._common import cache_dir as _cache_dir
from ._common import get_with_retry

ROOT = "https://archive.stsci.edu/pub/hlsp/candels/"

#: UVCANDELS (Mehta et al. 2024): ACS F435W over the central part of COSMOS and EGS, on the CANDELS grid.
UVCANDELS_ROOT = "https://archive.stsci.edu/hlsps/uvcandels/"

_ACS_BANDS = ("f435w", "f606w", "f775w", "f814w", "f850lp")
_COMMON = ("f606w", "f814w", "f125w", "f160w")
_UV = _COMMON + ("f435w",)
_GOODS = ("f606w", "f814w", "f850lp", "f105w", "f125w", "f160w")

#: CANDELS field -> directory under ROOT, short tag for cache names, whether ACS
#: and WFC3 live in separate 30mas-acs / 60mas-all folders, and the bands.
FIELDS = {
    "cosmos": {"dir": "cosmos/cos-tot", "tag": "cos", "split": False, "bands": _UV},
    "uds": {"dir": "uds/uds-tot", "tag": "uds", "split": False, "bands": _COMMON},
    "egs": {"dir": "egs/egs-tot", "tag": "egs", "split": True, "bands": _UV},
    "goods-n": {"dir": "goods-n/gn-tot", "tag": "gn", "split": True, "bands": _GOODS},
    "goods-s": {"dir": "goods-s/gs-tot", "tag": "gs", "split": False, "bands": _GOODS},
}
_KINDS = ("drz", "exp", "wht", "rms")
_BLOCK = 2880
#: Row ranges per HTTP request: below Apache's default MaxRanges (200), above
#: which a server sends the whole file instead.
_RANGES_PER_REQUEST = 100
_PART_HEAD = re.compile(rb"Content-Range: bytes (\d+)-(\d+)/\S+\r\n(?:[^\r\n]*\r\n)*?\r\n", re.IGNORECASE)

#: Header keywords of the distortion models of the input frames. The drizzled
#: mosaics have the distortion removed (CTYPE is a plain TAN), but the SIP terms
#: and the lookup-table keywords are still in the header: astropy would apply
#: the first and refuses to build a WCS from the second without the file (EGS).
_DISTORTION = re.compile(r"^(?:(?:A|B|AP|BP)_(?:ORDER|\d+_\d+)|CPDIS\d*|CQDIS\d*|CPERR\d*|CQERR\d*"
                         r"|D2IM\w*|DP[12](?:\..*)?)$")


def list_fields():
    """{field: bands} of the supported CANDELS fields."""
    return {name: info["bands"] for name, info in FIELDS.items()}


def mosaic_url(field, band, kind="drz", acs_scale="30mas"):
    """URL of the CANDELS total mosaic (`kind` = drz, exp, wht or rms) of one band."""
    field, band = str(field).lower(), str(band).lower()
    if field not in FIELDS:
        raise ValueError(f"field must be one of {sorted(FIELDS)}, got {field!r}")
    info = FIELDS[field]
    if band not in info["bands"]:
        raise ValueError(f"{field} has no {band} mosaic; bands: {list(info['bands'])}")
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {list(_KINDS)}, got {kind!r}")
    if acs_scale not in ("30mas", "60mas"):
        raise ValueError(f"acs_scale must be '30mas' or '60mas', got {acs_scale!r}")
    if band == "f435w":                         # UVCANDELS: its own archive tree, both scales
        if kind == "exp":
            raise ValueError("the UVCANDELS F435W mosaics have no exposure map (kind 'exp'); "
                             "use 'wht' or 'rms'")
        product = {"drz": "sci", "wht": "wht", "rms": "rms"}[kind]
        return (f"{UVCANDELS_ROOT}{field}/hlsp_uvcandels_hst_acs-wfc_{field}-{acs_scale}"
                f"_f435w_v1.0_{product}.fits")
    instrument = "acs" if band in _ACS_BANDS else "wfc3"
    mosaic = info["dir"].split("/")[1]          # cos-tot, egs-tot, gn-tot, ...
    if info["split"]:
        scale = acs_scale if instrument == "acs" else "60mas"
        folder = "30mas-acs/" if scale == "30mas" else "60mas-all/"
        stem = f"{instrument}_{mosaic}-{scale}"
    else:
        folder, stem = "", f"{instrument}_{mosaic}"
    return f"{ROOT}{info['dir']}/v1.0/{folder}hlsp_candels_hst_{stem}_{band}_v1.0_{kind}.fits"


def _read_primary_header(url):
    """(header, byte offset of the data) from the first few KB of the file."""
    size = 20 * _BLOCK
    while True:
        r = get_with_retry(url, headers={"Range": f"bytes=0-{size - 1}"})
        if r.status_code == 404:
            raise ValueError(f"no such mosaic on the archive: {url}")
        r.raise_for_status()
        raw = r.content
        for k in range(0, len(raw), _BLOCK):
            if b"END" + b" " * 77 in [raw[k + i:k + i + 80] for i in range(0, _BLOCK, 80)]:
                end = k + _BLOCK
                return fits.Header.fromstring(raw[:end].decode("ascii")), end
        if len(raw) < size:
            raise ValueError(f"no END card found in {url}")
        size *= 4


def _celestial_wcs(header):
    """Celestial WCS of a drizzled mosaic, without the leftover distortion keywords."""
    hd = header.copy()
    for key in [k for k in hd.keys() if _DISTORTION.match(k)]:
        del hd[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wcs = WCS(hd, naxis=2)
    wcs.sip = None
    return wcs


def _pixel_scale_arcsec(wcs):
    return float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.0)


def mosaic_info(field, band="f606w", kind="drz", acs_scale="30mas"):
    """Shape, pixel scale, centre and rotation of a CANDELS mosaic, from its header alone."""
    url = mosaic_url(field, band, kind, acs_scale)
    header, _ = _read_primary_header(url)
    wcs = _celestial_wcs(header)
    nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
    ra, dec = wcs.pixel_to_world_values(nx / 2.0, ny / 2.0)
    m = wcs.pixel_scale_matrix                  # sky displacement (east, north) per pixel step
    rotation = float(np.degrees(np.arctan2(m[0, 1], m[1, 1])))
    return {"url": url, "nx": nx, "ny": ny, "pixel_scale_arcsec": _pixel_scale_arcsec(wcs),
            "centre_ra": float(ra), "centre_dec": float(dec), "size_gb": nx * ny * 4 / 1e9,
            "rotation_deg": rotation}


def bounding_cutout_size(width_arcsec, height_arcsec, rotation_deg):
    """(width, height), along the mosaic's pixel axes, of a cutout that contains a
    north-up rectangle of the given size.

    ``mosaic_info(...)["rotation_deg"]`` is the angle of the mosaic's +y axis
    east of north. COSMOS, UDS and GOODS are north-up (0); EGS is rotated, and
    a cutout of the frame's own size would leave its corners without data.
    """
    c, s = abs(np.cos(np.radians(rotation_deg))), abs(np.sin(np.radians(rotation_deg)))
    return width_arcsec * c + height_arcsec * s, width_arcsec * s + height_arcsec * c


def _byterange_parts(r, first):
    """[(first byte, bytes)] of a 206 answer: the parts of a multipart/byteranges body, or its one range."""
    body = r.content
    if not r.headers.get("Content-Type", "").startswith("multipart/byteranges"):
        m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range", ""))
        return [(int(m.group(1)) if m else first, body)]
    parts, pos = [], 0
    while m := _PART_HEAD.search(body, pos):
        lo, hi = int(m.group(1)), int(m.group(2))
        parts.append((lo, body[m.end():m.end() + hi - lo + 1]))
        pos = m.end() + hi - lo + 1
    return parts


def _read_row_slices(url, offset, nx, x0, x1, y0, y1):
    """Columns x0..x1 of rows y0..y1 of a 32-bit image by HTTP multi-range requests.

    Pixel (x, y) starts at byte ``offset + (y * nx + x) * 4``, so each row is one
    range; up to :data:`_RANGES_PER_REQUEST` rows go in one request. Returns None
    if the server answers with the whole file (no multi-range support), unread.
    """
    out = np.empty((y1 - y0, x1 - x0), dtype=">f4")
    width = (x1 - x0) * 4
    for b0 in range(y0, y1, _RANGES_PER_REQUEST):
        ys = range(b0, min(b0 + _RANGES_PER_REQUEST, y1))
        starts = [offset + (y * nx + x0) * 4 for y in ys]
        r = get_with_retry(url, headers={"Range": "bytes=" + ",".join(f"{s}-{s + width - 1}" for s in starts)},
                           stream=True)
        if r.status_code == 200:
            r.close()
            return None
        r.raise_for_status()
        parts = _byterange_parts(r, starts[0])
        for y, s in zip(ys, starts):
            part = next(((lo, b) for lo, b in parts if lo <= s and s + width <= lo + len(b)), None)
            if part is None:
                raise RuntimeError(f"byte-range read failed: row {y} is missing from the answer of {url}")
            out[y - y0] = np.frombuffer(part[1], dtype=">f4", count=x1 - x0, offset=s - part[0])
    return out


def cutout_from_url(url, ra, dec, width_arcsec, height_arcsec, label="mosaic", max_download_mb=1500.0,
                    warn_empty=True):
    """Pixel-aligned cutout of a 32-bit FITS mosaic by HTTP byte-range reads.

    Only the cutout's columns of each row are read (multi-range requests); a
    server without multi-range support gets one read of the cutout's rows,
    whole (rows x mosaic width x 4 bytes), sliced in memory. `max_download_mb`
    caps the transfer. Returns ``(data, wcs, header)``: the float32 cutout, its
    celestial WCS, and the mosaic's header. The cutout is
    ``round(size / pixel scale)`` pixels, centred on (ra, dec) to a pixel.
    `label` names the mosaic in error messages.
    """
    header, offset = _read_primary_header(url)
    nx, ny = header["NAXIS1"], header["NAXIS2"]
    if header["BITPIX"] != -32:
        raise ValueError(f"unexpected BITPIX {header['BITPIX']} in {url}")
    wcs = _celestial_wcs(header)
    scale = _pixel_scale_arcsec(wcs)
    xc, yc = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
    if not (np.isfinite(xc) and np.isfinite(yc)):
        raise ValueError(f"({ra}, {dec}) is far from {label} (it does not project onto the mosaic)")
    npx = max(1, int(round(width_arcsec / scale)))
    npy = max(1, int(round(height_arcsec / scale)))
    x0, y0 = int(round(xc - npx / 2.0)), int(round(yc - npy / 2.0))   # fixed size, whatever the rounding
    x1, y1 = x0 + npx, y0 + npy
    if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
        raise ValueError(f"({ra}, {dec}) with a {width_arcsec}\" x {height_arcsec}\" patch is outside "
                         f"{label} (x {x0}..{x1} of {nx}, y {y0}..{y1} of {ny})")

    def too_big(mb, what):
        return ValueError(f"this patch needs {mb:.0f} MB of {what}, above max_download_mb={max_download_mb:.0f}; "
                          "use a smaller patch, acs_scale='60mas', or raise the limit")

    pixels_mb = (y1 - y0) * (x1 - x0) * 4 / 1e6
    if pixels_mb > max_download_mb:
        raise too_big(pixels_mb, "pixels")
    data = _read_row_slices(url, offset, nx, x0, x1, y0, y1) if x1 - x0 < nx else None
    if data is None:
        row_bytes = nx * 4
        transfer_mb = (y1 - y0) * row_bytes / 1e6
        if transfer_mb > max_download_mb:
            raise too_big(transfer_mb, f"whole mosaic rows ({nx} px wide; this server sends no column ranges)")
        first, last = offset + y0 * row_bytes, offset + y1 * row_bytes - 1
        r = get_with_retry(url, headers={"Range": f"bytes={first}-{last}"})
        r.raise_for_status()
        if r.status_code != 206 or len(r.content) != last - first + 1:
            raise RuntimeError(f"byte-range read failed (status {r.status_code}, {len(r.content)} bytes)")
        data = np.frombuffer(r.content, dtype=">f4").reshape(y1 - y0, nx)[:, x0:x1]
    data = data.astype(np.float32)
    if warn_empty:
        empty = float(np.mean(~np.isfinite(data) | (data == 0.0)))
        if empty > 0.2:
            warnings.warn(f"{empty:.0%} of this patch is empty (no data): it lies inside {label} "
                          "but largely outside the area it covers", UserWarning)
    out = _celestial_wcs(header)
    out.wcs.crpix = out.wcs.crpix - [x0, y0]
    return data, out, header


def _cached_cutout(path):
    with fits.open(path) as hdul:
        data, header = np.array(hdul[0].data, dtype=float), hdul[0].header.copy()
    return data, _celestial_wcs(header), float(header.get("ZPAB", float("nan"))), header


def _save_cutout(path, data, wcs, zp_ab, band, kind, url, field):
    hdr = wcs.to_header()
    hdr["BAND"] = band.upper()
    hdr["BUNIT"] = {"drz": "ELECTRONS/S", "exp": "s"}.get(kind, "")
    if np.isfinite(zp_ab):                      # a FITS header cannot hold a NaN: no keyword, no zero point
        hdr["ZPAB"] = (float(zp_ab), "AB zero point: m = ZPAB - 2.5 log10(e-/s)")
    hdr["SOURCE"] = url.rsplit("/", 1)[1]
    hdr["FIELD"] = field
    fits.PrimaryHDU(data, header=hdr).writeto(path, overwrite=True)
    return data.astype(float), _celestial_wcs(hdr), float(zp_ab), hdr


def fetch_candels_cutout(ra, dec, width_arcsec, height_arcsec, band="f606w", field="cosmos", kind="drz",
                         acs_scale="30mas", cache_dir=None, max_download_mb=1500.0):
    """Cutout of a CANDELS (or UVCANDELS F435W) mosaic centred on (ra, dec).

    Returns ``(data, wcs, zp_ab, header)``: `data` is (ny, nx) on the mosaic's
    pixel grid (north up except EGS), `wcs` its celestial WCS. `kind` picks
    the product: ``"drz"`` the science image in e-/s, ``"exp"`` the exposure
    map in seconds, ``"wht"`` / ``"rms"`` the weight and noise maps (`zp_ab`
    is NaN for all but ``"drz"``).
    """
    field, band = str(field).lower(), str(band).lower()
    url = mosaic_url(field, band, kind, acs_scale)          # validates field, band, kind
    info = FIELDS[field]
    coarse = (info["split"] or band == "f435w") and band in _ACS_BANDS and acs_scale == "60mas"
    tag = info["tag"] + ("-60mas" if coarse else "")
    path = _cache_dir(cache_dir) / (
        f"candels_{tag}_{band}{'' if kind == 'drz' else '_' + kind}_{ra:.5f}_{dec:+.5f}"
        f"_{width_arcsec:.1f}x{height_arcsec:.1f}.fits")
    if path.exists():
        return _cached_cutout(path)
    data, wcs, header = cutout_from_url(url, ra, dec, width_arcsec, height_arcsec,
                                        label=f"the CANDELS {field} {band} mosaic",
                                        max_download_mb=max_download_mb, warn_empty=(kind == "drz"))
    zp_ab = float("nan")
    if kind == "drz" and "PHOTFLAM" in header and "PHOTPLAM" in header:
        zp_ab = -2.5 * np.log10(header["PHOTFLAM"]) - 5.0 * np.log10(header["PHOTPLAM"]) - 2.408
    return _save_cutout(path, data, wcs, zp_ab, band, kind, url, field)


# ---------------------------------------------------------------- GOODS ACS (original survey)

GOODS_ROOT = "https://archive.stsci.edu/pub/hlsp/goods/v2/"
GOODS_FIELDS = {"goods-n": "n", "goods-s": "s"}
GOODS_BANDS = {"f435w": "b", "f606w": "v", "f775w": "i", "f850lp": "z"}

#: AB zero points of the v2.0 science images (e-/s), from the GOODS v2.0 documentation
#: (the PHOTFLAM keywords of these headers are zero).
GOODS_ZP_AB = {"f435w": 25.673, "f606w": 26.486, "f775w": 25.654, "f850lp": 24.862}

#: Net exposure [s] of a typical region of the v2.0 mosaics (GOODS v2.0 documentation);
#: the tiles have no exposure map.
GOODS_TYPICAL_EXPOSURE_S = {
    "goods-n": {"f435w": 7200.0, "f606w": 5650.0, "f775w": 8530.0, "f850lp": 24760.0},
    "goods-s": {"f435w": 7200.0, "f606w": 5450.0, "f775w": 7028.0, "f850lp": 18232.0},
}
_GOODS_KINDS = ("drz", "wht")


def _goods_check(field, band, kind="drz"):
    field, band = str(field).lower(), str(band).lower()
    if field not in GOODS_FIELDS:
        raise ValueError(f"field must be one of {sorted(GOODS_FIELDS)}, got {field!r}")
    if band not in GOODS_BANDS:
        raise ValueError(f"band must be one of {sorted(GOODS_BANDS)}, got {band!r}")
    if kind not in _GOODS_KINDS:
        raise ValueError(f"kind must be one of {list(_GOODS_KINDS)}, got {kind!r}")
    return field, band


def goods_tile_url(field, band, section, kind="drz"):
    """URL of one GOODS v2.0 tile, e.g. ``section="sect23"``."""
    field, band = _goods_check(field, band, kind)
    return f"{GOODS_ROOT}h_{GOODS_FIELDS[field]}{GOODS_BANDS[band]}_{section}_v2.0_{kind}_img.fits"


@functools.lru_cache(maxsize=None)
def list_goods_sections(field, band):
    """The tile names of a field and band (``"sect11"``, ...), from the archive listing."""
    field, band = _goods_check(field, band)
    page = get_with_retry(GOODS_ROOT).text
    pattern = rf'href="h_{GOODS_FIELDS[field]}{GOODS_BANDS[band]}_(sect\d+)_v2\.0_drz_img\.fits"'
    return tuple(sorted(set(re.findall(pattern, page))))


@functools.lru_cache(maxsize=None)
def _goods_tile_geometry(field, band, section):
    header, _ = _read_primary_header(goods_tile_url(field, band, section))
    return int(header["NAXIS1"]), int(header["NAXIS2"]), _celestial_wcs(header)


def find_goods_tile(field, band, ra, dec, width_arcsec, height_arcsec):
    """The GOODS tile that contains the whole patch centred on (ra, dec)."""
    field, band = _goods_check(field, band)
    partial = []
    for section in list_goods_sections(field, band):
        nx, ny, wcs = _goods_tile_geometry(field, band, section)
        scale = _pixel_scale_arcsec(wcs)
        x, y = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
        hx, hy = 0.5 * width_arcsec / scale, 0.5 * height_arcsec / scale
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if hx <= x <= nx - hx and hy <= y <= ny - hy:
            return section
        if -hx < x < nx + hx and -hy < y < ny + hy:
            partial.append(section)
    if partial:
        raise ValueError(f"the {width_arcsec:.0f}\" x {height_arcsec:.0f}\" patch at ({ra}, {dec}) crosses "
                         f"the boundary of the GOODS tiles {partial}: move its centre or make it smaller")
    raise ValueError(f"({ra}, {dec}) is outside the {field} ACS mosaics")


def fetch_goods_cutout(ra, dec, width_arcsec, height_arcsec, band="f606w", field="goods-s", kind="drz",
                       cache_dir=None, max_download_mb=1500.0):
    """Cutout of a GOODS v2.0 ACS mosaic centred on (ra, dec).

    Returns ``(data, wcs, zp_ab, header)`` like :func:`fetch_candels_cutout`:
    `data` is the science image in e-/s for ``kind="drz"`` or the inverse
    variance weights for ``"wht"`` (`zp_ab` is then NaN); 30 mas, north up.
    """
    field, band = _goods_check(field, band, kind)
    path = _cache_dir(cache_dir) / (
        f"goods_{GOODS_FIELDS[field]}_{band}{'' if kind == 'drz' else '_' + kind}"
        f"_{ra:.5f}_{dec:+.5f}_{width_arcsec:.1f}x{height_arcsec:.1f}.fits")
    if path.exists():
        return _cached_cutout(path)
    section = find_goods_tile(field, band, ra, dec, width_arcsec, height_arcsec)
    url = goods_tile_url(field, band, section, kind)
    data, wcs, _ = cutout_from_url(url, ra, dec, width_arcsec, height_arcsec,
                                   label=f"the GOODS {field} {band} tile {section}",
                                   max_download_mb=max_download_mb, warn_empty=(kind == "drz"))
    zp_ab = GOODS_ZP_AB[band] if kind == "drz" else float("nan")
    return _save_cutout(path, data, wcs, zp_ab, band, kind, url, field)


def exposure_time(field, band, ra, dec, width_arcsec, height_arcsec, cache_dir=None, max_download_mb=2000.0):
    """HST exposure [s] of a band over a patch.

    The median of the CANDELS exposure map over the patch where CANDELS has
    the band with an exposure map; otherwise (F435W and F775W in the GOODS
    fields) the typical GOODS v2.0 exposure, :data:`GOODS_TYPICAL_EXPOSURE_S`.
    """
    field, band = str(field).lower(), str(band).lower()
    if field in FIELDS and band in FIELDS[field]["bands"] and band != "f435w":
        exp_map = fetch_candels_cutout(ra, dec, width_arcsec, height_arcsec, band, field=field, kind="exp",
                                       cache_dir=cache_dir, max_download_mb=max_download_mb)[0]
        return float(np.median(exp_map))
    if field in GOODS_TYPICAL_EXPOSURE_S and band in GOODS_TYPICAL_EXPOSURE_S[field]:
        return GOODS_TYPICAL_EXPOSURE_S[field][band]
    raise ValueError(f"no exposure map or typical exposure for {band} in {field}")


def survey_for(field, band):
    """``"candels"`` or ``"goods"``: the survey :func:`fetch_cutout` reads a band of a field from.

    CANDELS (with UVCANDELS F435W in COSMOS and EGS) where it has the band, for
    its exposure maps and newer reduction; the original GOODS mosaics for the
    GOODS bands CANDELS lacks (F435W and F775W in GOODS-N and GOODS-S).
    """
    field, band = str(field).lower(), str(band).lower()
    if field in FIELDS and band in FIELDS[field]["bands"]:
        return "candels"
    if field in GOODS_FIELDS and band in GOODS_BANDS:
        return "goods"
    raise ValueError(f"no HST mosaic of {band} in {field}; CANDELS bands: {list_fields().get(field)}")


def fetch_cutout(ra, dec, width_arcsec, height_arcsec, band, field, cache_dir=None, max_download_mb=2000.0):
    """Cutout of one band of a field from whichever survey has it (:func:`survey_for`).

    Returns ``(data, wcs, zp_ab, header)`` in e-/s, like :func:`fetch_candels_cutout`.
    """
    fetch = fetch_candels_cutout if survey_for(field, band) == "candels" else fetch_goods_cutout
    return fetch(ra, dec, width_arcsec, height_arcsec, band, field=field, cache_dir=cache_dir,
                 max_download_mb=max_download_mb)


# ---------------------------------------------------------------- 3D-HST catalog

THREEDHST_BASE = "https://archive.stsci.edu/missions/hlsp/3d-hst/RELEASE_V4.0/Photometry/"
THREEDHST_FIELDS = {"goods-n": ("GOODS-N", "goodsn"), "goods-s": ("GOODS-S", "goodss")}
_THREEDHST_PARTS = {"cat": "Catalog", "zout": "Eazy", "fout": "Fast"}


def threedhst_url(field, part):
    """URL of one 3D-HST v4.1 FITS catalog: `part` ``"cat"``, ``"zout"`` (EAZY) or ``"fout"`` (FAST)."""
    field = str(field).lower()
    if field not in THREEDHST_FIELDS:
        raise ValueError(f"field must be one of {sorted(THREEDHST_FIELDS)}, got {field!r}")
    if part not in _THREEDHST_PARTS:
        raise ValueError(f"part must be one of {list(_THREEDHST_PARTS)}, got {part!r}")
    directory, stem = THREEDHST_FIELDS[field]
    return (f"{THREEDHST_BASE}{directory}/{stem}_3dhst.v4.1.cats/{_THREEDHST_PARTS[part]}/"
            f"{stem}_3dhst.v4.1.{part}.FITS")


#: 3D-HST catalog columns kept by :func:`fetch_3dhst` besides the redshifts, masses and SFRs:
#: SExtractor shapes on the WFC3 near-infrared detection image (0.06" pixels) and total
#: optical fluxes (AB zero point 25) where the field has them.
THREEDHST_SHAPE_COLUMNS = ("use_phot", "flux_radius", "a_image", "b_image", "theta_j2000")
THREEDHST_OPTICAL_FLUXES = ("f_f435w", "f_f606w", "f_f775w", "f_f814w", "f_f850lp")

#: Pixel scale of the 3D-HST WFC3 detection image, the unit of ``flux_radius``, ``a_image``, ``b_image`` [arcsec].
THREEDHST_PIXEL_ARCSEC = 0.06


def fetch_3dhst(field="goods-n", cache_dir=None):
    """The 3D-HST v4.1 catalog of a field (Skelton et al. 2014) as one table.

    Columns ``id ra dec z_spec star_flag z_peak lmass lsfr``: the
    spectroscopic redshift (-1 where there is none), the EAZY photometric
    redshift, and the FAST stellar mass (log10 Msun) and star formation rate
    (log10 Msun/yr) from SED fits at the best redshift; masses and SFRs of
    faint galaxies are uncertain by a factor of a few. Also
    :data:`THREEDHST_SHAPE_COLUMNS` (``use_phot`` = 1 for good photometry;
    ``theta_j2000`` is measured from east towards north, so the position
    angle east of north is 90 - ``theta_j2000``) and the
    :data:`THREEDHST_OPTICAL_FLUXES` the field has. About 40 MB is downloaded
    once; the table is cached.
    """
    from astropy.table import Table, join

    field = str(field).lower()
    path = _cache_dir(cache_dir) / f"3dhst_{field}_v4.1_catalog.fits"
    if path.exists():
        return Table.read(path)
    tables = {part: Table.read(io.BytesIO(get_with_retry(threedhst_url(field, part)).content), format="fits")
              for part in _THREEDHST_PARTS}
    cat = tables["cat"]
    keep = ["id", "ra", "dec", "z_spec", "star_flag"] + [c for c in THREEDHST_SHAPE_COLUMNS + THREEDHST_OPTICAL_FLUXES
                                                         if c in cat.colnames]
    out = join(join(cat[keep], tables["zout"]["id", "z_peak"], keys="id"),
               tables["fout"]["id", "lmass", "lsfr"], keys="id")
    out.sort("id")
    out.write(path, overwrite=True)
    return out
