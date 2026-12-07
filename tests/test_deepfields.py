"""Offline checks of wcc_sim.deepfields (no archive access: HTTP is faked)."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

RA0, DEC0 = 189.2, 62.2


def _tan_wcs(scale_arcsec, crpix, ra=RA0, dec=DEC0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = crpix
    w.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    return w


def _blob_field(n=300, scale=0.03, sky=0.0, seed=0):
    """A Gaussian galaxy on noise, with a WCS at (RA0, DEC0)."""
    yy, xx = np.mgrid[:n, :n]
    rng = np.random.default_rng(seed)
    img = 0.5 * np.exp(-((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / 50.0) + rng.normal(sky, 0.01, (n, n))
    return img, _tan_wcs(scale, [n / 2, n / 2])


def test_cache_dir_default_env_and_explicit(tmp_path, monkeypatch):
    from wcc_sim.deepfields import cache_dir

    monkeypatch.delenv("WCC_SIM_DEEPFIELDS_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert cache_dir() == tmp_path / "home" / ".cache" / "wcc_sim" / "deepfields"
    monkeypatch.setenv("WCC_SIM_DEEPFIELDS_CACHE", str(tmp_path / "env"))
    assert cache_dir() == tmp_path / "env" and (tmp_path / "env").is_dir()
    assert cache_dir(tmp_path / "given") == tmp_path / "given"


def test_mosaic_url_picks_instrument_and_archive():
    from wcc_sim.deepfields import hst

    assert hst.mosaic_url("cosmos", "f606w").endswith("cos-tot/v1.0/hlsp_candels_hst_acs_cos-tot_f606w_v1.0_drz.fits")
    assert "60mas-all/hlsp_candels_hst_wfc3_gn-tot-60mas_f160w" in hst.mosaic_url("goods-n", "f160w")
    assert "30mas-acs/hlsp_candels_hst_acs_gn-tot-30mas_f814w" in hst.mosaic_url("goods-n", "F814W", "exp")
    assert hst.mosaic_url("egs", "f435w").startswith(hst.UVCANDELS_ROOT)
    with pytest.raises(ValueError, match="no f435w"):
        hst.mosaic_url("goods-n", "f435w")
    with pytest.raises(ValueError, match="no exposure map"):
        hst.mosaic_url("cosmos", "f435w", "exp")


def test_bounding_cutout_size():
    from wcc_sim.deepfields.hst import bounding_cutout_size

    assert bounding_cutout_size(52.0, 35.0, 0.0) == pytest.approx((52.0, 35.0))
    assert bounding_cutout_size(52.0, 35.0, 90.0) == pytest.approx((35.0, 52.0))


def test_cutout_by_byte_range_matches_slice(tmp_path, monkeypatch):
    """A fake archive serves a small mosaic by byte ranges; the cutout equals the slice."""
    import io

    from wcc_sim.deepfields import hst

    mosaic = np.arange(200 * 300, dtype=">f4").reshape(200, 300)
    w = _tan_wcs(0.03, [150.5, 100.5])
    buf = io.BytesIO()
    fits.PrimaryHDU(mosaic, header=w.to_header()).writeto(buf)
    raw = buf.getvalue()

    class Resp:
        def __init__(self, content, status):
            self.content, self.status_code = content, status

        def raise_for_status(self):
            pass

        def close(self):
            pass

    def fake_get(url, headers=None, **kw):
        rng = headers["Range"].split("=")[1]
        if "," in rng:                                    # no multi-range support: the whole file (whole-row fallback)
            return Resp(raw, 200)
        first, last = (int(v) for v in rng.split("-"))
        return Resp(raw[first:last + 1], 206)

    monkeypatch.setattr(hst, "get_with_retry", fake_get)
    ra, dec = w.pixel_to_world_values(149.7, 99.7)       # off the half-pixel tie: corner (130, 90)
    data, cut_wcs, _ = hst.cutout_from_url("fake://m.fits", ra, dec, 1.2, 0.6, warn_empty=False)
    assert data.shape == (20, 40)
    np.testing.assert_array_equal(data, mosaic[90:110, 130:170])
    np.testing.assert_allclose(cut_wcs.wcs.crpix, w.wcs.crpix - [130, 90])
    with pytest.raises(ValueError, match="max_download_mb"):
        hst.cutout_from_url("fake://m.fits", ra, dec, 1.2, 0.6, max_download_mb=1e-3)
    with pytest.raises(ValueError, match="outside"):
        hst.cutout_from_url("fake://m.fits", ra, dec, 100.0, 0.6)


def test_exposure_time_routes_by_band(monkeypatch):
    from wcc_sim.deepfields import hst

    assert hst.exposure_time("goods-n", "f435w", RA0, DEC0, 52, 35) == hst.GOODS_TYPICAL_EXPOSURE_S["goods-n"]["f435w"]
    seen = {}

    def fake_cutout(ra, dec, w, h, band, field, kind, **kw):
        seen.update(band=band, kind=kind)
        return np.array([[100.0, 200.0], [300.0, 9000.0]]), None, np.nan, None

    monkeypatch.setattr(hst, "fetch_candels_cutout", fake_cutout)
    assert hst.exposure_time("goods-n", "f606w", RA0, DEC0, 52, 35) == 250.0
    assert seen == {"band": "f606w", "kind": "exp"}
    with pytest.raises(ValueError, match="no exposure"):
        hst.exposure_time("uds", "f435w", RA0, DEC0, 52, 35)


def test_mask_to_sources_keeps_the_galaxy_only():
    from wcc_sim.deepfields.from_image import mask_to_sources

    img, _ = _blob_field()
    clean = mask_to_sources(img)
    assert clean[150, 150] == img[150, 150]
    assert np.count_nonzero(clean) < 0.05 * clean.size
    assert not mask_to_sources(np.random.default_rng(1).normal(0, 1, (100, 100))).any()


def test_image_component_removes_the_sky():
    pytest.importorskip("photutils")
    from wcc_sim import ImageComponent
    from wcc_sim.deepfields.from_image import image_component, mask_to_sources

    img, w = _blob_field(sky=0.05)                   # sky = 5 x the pixel noise
    comp = image_component(img, w, 26.5)
    assert isinstance(comp, ImageComponent)
    kept = np.asarray(comp.data)
    assert np.count_nonzero(kept) < 0.05 * kept.size
    assert np.count_nonzero(mask_to_sources(img)) > 0.5 * img.size   # without sky removal, the sky passes


def test_surface_brightness_units():
    from wcc_sim.deepfields.images import nanomaggies_per_arcsec2, wcc_nanomaggies_per_arcsec2
    from wcc_sim.starflux import rate_for_ab

    # a pixel of AB 22.5 is 1 nanomaggy; per arcsec^2 that is / pixel area
    assert nanomaggies_per_arcsec2(1.0, 22.5, 0.5) == pytest.approx(4.0)
    assert nanomaggies_per_arcsec2(10.0, 25.0, 1.0) == pytest.approx(1.0)
    # WCC: the e- of an AB 20 source over 100 s is 10 nanomaggies
    e = rate_for_ab(20.0, "zwo:r") * 100.0
    assert wcc_nanomaggies_per_arcsec2(e, 100.0, "zwo:r", 1.0) == pytest.approx(10.0, rel=1e-6)


def test_bin_image_and_bin_wcs_agree():
    from wcc_sim.deepfields.images import bin_image, bin_wcs

    w = _tan_wcs(0.03, [50.5, 40.5])
    a = np.arange(80 * 100, dtype=float).reshape(80, 100)
    assert bin_image(a, 2).shape == (40, 50)
    assert bin_image(a, 2)[0, 0] == pytest.approx(a[:2, :2].mean())
    b = bin_wcs(w, 2)
    np.testing.assert_allclose(b.pixel_to_world_values(0, 0), w.pixel_to_world_values(0.5, 0.5), atol=1e-12)


def test_colour_image_and_grey():
    pytest.importorskip("photutils")
    from wcc_sim.deepfields.images import COLOUR_PRESETS, colour_image, grey

    img, _ = _blob_field(n=200)
    for preset in COLOUR_PRESETS:
        rgb = colour_image(img, 0.8 * img, 0.6 * img, 0.03, preset=preset)
        assert rgb.shape == (200, 200, 3) and rgb.dtype == np.uint8
        assert rgb[100, 100].min() > rgb[5, 5].max()          # the galaxy is brighter than the sky
    g = grey(np.where(np.arange(200)[:, None] < 5, np.nan, img))
    assert g.min() >= 0 and g.max() <= 1 and np.isfinite(g).all()
    with pytest.raises(KeyError):
        colour_image(img, img, img, 0.03, preset="nope")


def test_sky_box_wraps_at_ra_zero():
    from wcc_sim.deepfields._common import sky_box

    ranges, (dlo, dhi) = sky_box(0.001, 0.0, 36.0)
    assert len(ranges) == 2 and ranges[0][1] == 360.0 and ranges[1][0] == 0.0
    assert dhi - dlo == pytest.approx(0.02)
    assert len(sky_box(180.0, 60.0, 36.0)[0]) == 1


def test_match_catalog():
    from wcc_sim.deepfields import match_catalog

    table = Table({"ra": [RA0, RA0 + 1 / 3600], "dec": [DEC0, DEC0]})
    idx, sep = match_catalog([RA0 + 0.95 / 3600, RA0 + 0.2], [DEC0, DEC0], table)
    assert list(idx) == [1, -1]
    assert sep[0] < 0.1


def _tractor_table():
    d = 1 / 3600
    return Table({"ra": [RA0, RA0 + 2 * d, RA0 - 2 * d, RA0], "dec": [DEC0, DEC0 + d, DEC0, DEC0 - 2 * d],
                  "type": ["EXP", "DEV", "SER", "PSF"], "shape_r": [0.8, 1.2, 0.5, 0.0],
                  "shape_e1": [0.2, 0.0, -0.1, 0.0], "shape_e2": [0.1, 0.3, 0.0, 0.0],
                  "sersic": [1.0, 4.0, 2.5, 0.0], "flux_g": [5.0, 3.0, 2.0, 1.0], "flux_r": [8.0, 5.0, 3.0, 1.0],
                  "flux_z": [10.0, 7.0, 4.0, 1.0], "mw_transmission_r": [1.0] * 4})


def test_ab_mag_in_band():
    from wcc_sim.deepfields.from_catalog import ab_mag_in_band

    t = _tractor_table()
    assert ab_mag_in_band(t, "zwo:r")[0] == pytest.approx(22.5 - 2.5 * np.log10(8.0))
    assert ab_mag_in_band(t, "zwo:i")[0] == pytest.approx(22.5 - 2.5 * np.log10(np.sqrt(8.0 * 10.0)))
    t["flux_r"][1] = -1.0
    assert np.isinf(ab_mag_in_band(t, "zwo:r")[1])
    with pytest.raises(ValueError, match="no Legacy Surveys band"):
        ab_mag_in_band(t, "qcmos:bb")


def test_tractor_to_sersic():
    from wcc_sim import detector_frame
    from wcc_sim.deepfields.from_catalog import tractor_to_sersic

    frame = detector_frame("zwo:r", (RA0, DEC0), shape=(256, 256))
    comps, truth = tractor_to_sersic(_tractor_table(), frame, "zwo:r")
    assert len(comps) == 3 and list(truth["type"]) == ["EXP", "DEV", "SER"]     # the PSF row is dropped
    assert list(truth["n"]) == [1.0, 4.0, 2.5]
    e = np.hypot(0.2, 0.1)
    assert truth["ellip"][0] == pytest.approx(1 - (1 - e) / (1 + e))
    assert truth["pa_sky_deg"][1] == pytest.approx(45.0)
    # brighter in the band -> brighter (smaller) G-equivalent magnitude
    assert np.all(np.diff(truth["total_mag_G"]) > 0)
    assert len(tractor_to_sersic(_tractor_table(), frame, "zwo:r", max_mag=21.0)[0]) == 2   # r = 20.24, 20.75, 21.31


def test_desi_cutout_is_cached(tmp_path, monkeypatch):
    import io

    from wcc_sim.deepfields import desi

    buf = io.BytesIO()
    fits.PrimaryHDU(np.ones((1, 8, 8), np.float32), header=_tan_wcs(0.262, [4.5, 4.5]).to_header()).writeto(buf)
    calls = []

    class Resp:
        content, status_code = buf.getvalue(), 200

        def raise_for_status(self):
            pass

    def fake_get(url, params=None, **kw):
        calls.append(params)
        return Resp()

    monkeypatch.setattr(desi, "get_with_retry", fake_get)
    data, w = desi.fetch_cutout(RA0, DEC0, 8 * 0.262, band="g", cache_dir=tmp_path)
    data2, _ = desi.fetch_cutout(RA0, DEC0, 8 * 0.262, band="g", cache_dir=tmp_path)
    assert data.shape == (8, 8) and np.all(data2 == 1.0)
    assert len(calls) == 1 and calls[0]["size"] == 8 and calls[0]["bands"] == "g"


def test_survey_for_and_fetch_cutout_dispatch(monkeypatch):
    from wcc_sim.deepfields import hst

    assert hst.survey_for("goods-n", "F606W") == "candels"
    assert hst.survey_for("goods-n", "f435w") == "goods"          # CANDELS has no f435w in GOODS
    assert hst.survey_for("cosmos", "f435w") == "candels"         # UVCANDELS
    with pytest.raises(ValueError, match="no HST mosaic"):
        hst.survey_for("uds", "f435w")
    calls = []
    monkeypatch.setattr(hst, "fetch_candels_cutout", lambda *a, **k: calls.append("candels"))
    monkeypatch.setattr(hst, "fetch_goods_cutout", lambda *a, **k: calls.append("goods"))
    hst.fetch_cutout(RA0, DEC0, 10, 10, "f435w", "goods-n")
    hst.fetch_cutout(RA0, DEC0, 10, 10, "f814w", "goods-n")
    assert calls == ["goods", "candels"]


def test_frame_box_covers_a_rotated_frame():
    from wcc_sim import detector_frame
    from wcc_sim.deepfields.from_image import frame_box

    frame = detector_frame("zwo:r", (RA0, DEC0), shape=(600, 1200))
    w, h = 1200 * frame.plate_scale_mas / 1000, 600 * frame.plate_scale_mas / 1000
    ra, dec, bw, bh = frame_box(frame, margin_arcsec=0.0)
    assert (ra, dec) == pytest.approx((RA0, DEC0), abs=1e-6)
    assert (bw, bh) == pytest.approx((w, h), rel=1e-3)
    rotated = detector_frame("zwo:r", (RA0, DEC0), shape=(600, 1200), pa=90.0)
    assert frame_box(rotated, margin_arcsec=0.0)[2:] == pytest.approx((h, w), rel=1e-3)
    assert frame_box(frame, margin_arcsec=2.0)[2] == pytest.approx(w + 4.0, rel=1e-3)


def test_hst_component_picks_band_and_exposure(monkeypatch):
    pytest.importorskip("photutils")
    from wcc_sim import ImageComponent, detector_frame
    from wcc_sim.deepfields import from_image, hst

    img, w = _blob_field()
    seen = {}

    def fake_cutout(ra, dec, width, height, band, field, cache_dir=None):
        seen["band"] = band
        return img, w, 26.0, None

    monkeypatch.setattr(hst, "fetch_cutout", fake_cutout)
    monkeypatch.setattr(hst, "exposure_time", lambda field, band, *a, **k: 1234.0)
    frame = detector_frame("zwo:i", (RA0, DEC0), shape=(256, 256))
    comp, t = from_image.hst_component(frame, "goods-n")
    assert isinstance(comp, ImageComponent) and t == 1234.0 and seen["band"] == "f814w"
    from_image.hst_component(frame, "goods-n", band="f850lp")
    assert seen["band"] == "f850lp"
    with pytest.raises(ValueError, match="no HST band"):
        from_image.hst_component(detector_frame("qcmos:bb", (RA0, DEC0), shape=(64, 64)), "goods-n")


def test_get_with_retry_retries_broken_transfers(monkeypatch):
    import requests

    from wcc_sim.deepfields import _common

    outcomes = [requests.exceptions.ChunkedEncodingError("reset"), requests.ConnectionError("refused")]

    class Ok:
        status_code = 206

    def fake_get(*a, **k):
        if outcomes:
            raise outcomes.pop(0)
        return Ok()

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(_common.time, "sleep", lambda s: None)
    assert _common.get_with_retry("fake://x").status_code == 206


def _threedhst_table():
    d = 1 / 3600
    return Table({"ra": [RA0, RA0 + 2 * d, RA0 - 2 * d, RA0], "dec": [DEC0, DEC0 + d, DEC0, DEC0 - 2 * d],
                  "star_flag": [0, 0, 1, 2], "use_phot": [1, 1, 1, 0], "flux_radius": [5.0, 3.0, 2.0, 4.0],
                  "a_image": [4.0, 2.0, 1.0, 2.0], "b_image": [2.0, 2.0, 1.0, 1.0],
                  "theta_j2000": [30.0, 0.0, 0.0, 0.0], "f_f435w": [10.0, 5.0, 1.0, 1.0],
                  "f_f606w": [20.0, 8.0, 1.0, 1.0], "f_f775w": [25.0, 9.0, 1.0, 1.0]})


def test_threedhst_to_sersic():
    from wcc_sim import detector_frame
    from wcc_sim.deepfields.from_catalog import threedhst_to_sersic

    frame = detector_frame("zwo:r", (RA0, DEC0), shape=(256, 256))
    comps, truth = threedhst_to_sersic(_threedhst_table(), frame, "zwo:r")
    assert len(comps) == 2                                   # the star and the bad-photometry row are dropped
    assert list(truth["n"]) == [1.0, 1.0]
    assert truth["r_eff_arcsec"][0] == pytest.approx(5.0 * 0.06)
    assert truth["ellip"][0] == pytest.approx(0.5)
    assert truth["pa_sky_deg"][0] == pytest.approx(60.0)    # 90 - theta_j2000
    assert truth["mag_ab_band"][0] == pytest.approx(25.0 - 2.5 * np.log10(20.0))
    _, ti = threedhst_to_sersic(_threedhst_table(), frame, "zwo:i", n=2.0)
    assert ti["mag_ab_band"][0] == pytest.approx(25.0 - 2.5 * np.log10(25.0))   # F775W: no F814W column
    assert list(ti["n"]) == [2.0, 2.0]
    with pytest.raises(ValueError, match="none of"):
        threedhst_to_sersic(_threedhst_table(), frame, "zwo:z")
    with pytest.raises(ValueError, match="no 3D-HST band"):
        threedhst_to_sersic(_threedhst_table(), frame, "qcmos:bb")


def test_sersic_components_clips_and_drops():
    from wcc_sim import detector_frame
    from wcc_sim.deepfields.from_catalog import MAX_ELLIP, N_RANGE, sersic_components

    frame = detector_frame("zwo:r", (RA0, DEC0), shape=(256, 256))
    cat = Table({"ra": [RA0] * 4, "dec": [DEC0] * 4, "n": [10.0, 0.1, 1.0, 1.0], "r_eff_arcsec": [0.5, 0.5, np.nan, 0.5],
                 "ellip": [0.99, 0.2, 0.2, 0.2], "pa_sky_deg": [190.0, 0.0, 0.0, 0.0], "mag": [21.0, 22.0, 22.0, np.nan]})
    comps, truth = sersic_components(cat, frame, "zwo:r", "mag")
    assert len(comps) == 2                                   # no size, no magnitude: dropped
    assert list(truth["n"]) == [N_RANGE[1], N_RANGE[0]] and truth["ellip"][0] == MAX_ELLIP
    assert truth["pa_sky_deg"][0] == pytest.approx(10.0)
