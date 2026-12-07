"""Offline tests of the data access in wcc_sim.deepfields (no network, faked responses).

* desi.fetch_tractor: Data Lab first, retries, fall back to the legacysurvey.org viewer,
  caching, column/row handling of the viewer table.
* hst (CANDELS, UVCANDELS and GOODS): URL layout of the five CANDELS fields, validation,
  the WCS of headers that carry distortion keywords, byte-range cutouts from a synthetic
  mosaic, retries, GOODS tiles, the 3D-HST catalog.
* desi spectra (SPARCL) and positional matching.

Ported from the tests of the scripts these modules replace.
"""

import io
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from astropy.io import fits
from astropy.table import Table

from wcc_sim.deepfields import _common, desi, from_image, hst, match_catalog


@pytest.fixture(autouse=True)
def _own_cache(tmp_path_factory, monkeypatch):
    """Each test caches in its own directory, never in ~/.cache."""
    monkeypatch.setenv("WCC_SIM_DEEPFIELDS_CACHE", str(tmp_path_factory.mktemp("cache")))


COLS = desi.TRACTOR_COLUMNS


def _tractor_table(n=3, source_tag=0.0):
    return Table({
        "ra": np.full(n, 150.1), "dec": np.full(n, 2.2),
        "type": np.array(["EXP", "DEV", "PSF", "REX"][:n]),
        "shape_r": np.linspace(0.5, 1.5, n), "shape_e1": np.zeros(n), "shape_e2": np.zeros(n),
        "sersic": np.ones(n), "flux_g": np.full(n, 1.0 + source_tag), "flux_r": np.full(n, 2.0),
        "flux_z": np.full(n, 3.0), "mw_transmission_r": np.full(n, 0.96),
    })


@pytest.fixture
def fetchers(monkeypatch):
    """Replace both Tractor services; the returned dict counts calls and sets behaviour."""
    state = {"datalab": 0, "viewer": 0, "datalab_fails": False, "viewer_fails": False}

    def datalab(release, ra, dec, radius, timeout):
        state["datalab"] += 1
        if state["datalab_fails"]:
            raise OSError("502 Bad Gateway")
        return _tractor_table(source_tag=0.0)

    def viewer(release, ra, dec, radius, timeout):
        state["viewer"] += 1
        if state["viewer_fails"]:
            raise OSError("viewer down")
        return _tractor_table(source_tag=1.0)

    monkeypatch.setattr(desi, "_tractor_datalab", datalab)
    monkeypatch.setattr(desi, "_tractor_viewer", viewer)
    return state


class TestFetchTractor:
    def test_datalab_answers_and_viewer_is_not_called(self, fetchers):
        t = desi.fetch_tractor(150.1, 2.2, 30.0, backoff_s=0)
        assert fetchers == {**fetchers, "datalab": 1, "viewer": 0}
        assert t.meta["source"] == "datalab"

    def test_falls_back_to_viewer_after_retries_with_a_warning(self, fetchers):
        fetchers["datalab_fails"] = True
        with pytest.warns(UserWarning, match="came from viewer"):
            t = desi.fetch_tractor(150.1, 2.2, 30.0, retries=2, backoff_s=0)
        assert fetchers["datalab"] == 3 and fetchers["viewer"] == 1      # 1 try + 2 retries, then the viewer
        assert t.meta["source"] == "viewer"
        assert float(t["flux_g"][0]) == 2.0                                # the viewer's table

    def test_both_failing_raises_with_every_error(self, fetchers):
        fetchers["datalab_fails"] = fetchers["viewer_fails"] = True
        with pytest.raises(RuntimeError) as err:
            desi.fetch_tractor(150.1, 2.2, 30.0, retries=0, backoff_s=0)
        assert "datalab" in str(err.value) and "viewer" in str(err.value)

    def test_single_source_does_not_fall_back(self, fetchers):
        fetchers["datalab_fails"] = True
        with pytest.raises(RuntimeError):
            desi.fetch_tractor(150.1, 2.2, 30.0, source="datalab", retries=0, backoff_s=0)
        assert fetchers["viewer"] == 0
        t = desi.fetch_tractor(150.1, 2.2, 30.0, source="viewer", backoff_s=0)
        assert t.meta["source"] == "viewer"

    def test_unknown_source_is_rejected(self, fetchers):
        with pytest.raises(ValueError, match="source"):
            desi.fetch_tractor(150.1, 2.2, 30.0, source="mars")

    def test_result_is_cached_and_the_cache_needs_no_network(self, fetchers, tmp_path):
        first = desi.fetch_tractor(150.1, 2.2, 30.0, cache_dir=str(tmp_path), backoff_s=0)
        fetchers["datalab_fails"] = fetchers["viewer_fails"] = True
        again = desi.fetch_tractor(150.1, 2.2, 30.0, cache_dir=str(tmp_path), backoff_s=0)
        assert len(again) == len(first) and fetchers["datalab"] == 1


class _Resp:
    def __init__(self, content=b"", status=200, headers=None):
        self.content, self.status_code, self.headers = content, status, headers or {}

    def close(self):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(f"HTTP {self.status_code}")


class TestViewerTable:
    def _viewer_fits(self):
        tab = _tractor_table(4)
        tab["type"] = np.array(["EXP ", "DEV ", "PSF ", "REX "])      # padded, as in the FITS table
        tab["brick_primary"] = np.array([True, False, True, True])
        tab["objid"] = np.arange(4)                                     # extra columns are dropped
        buf = io.BytesIO()
        tab.write(buf, format="fits")
        return buf.getvalue()

    def test_keeps_primary_rows_strips_types_and_selects_columns(self, monkeypatch):
        calls = []
        monkeypatch.setattr(requests, "get", lambda url, params=None, **k: calls.append((url, params)) or _Resp(self._viewer_fits()))
        t = desi._tractor_viewer("ls_dr10", 150.1, 2.2, 30.0, timeout=5)
        assert t.colnames == COLS
        assert list(t["type"]) == ["EXP", "PSF", "REX"]                 # the brick_primary == False row is gone
        assert "ls-dr10" in calls[0][0] and len(calls) == 1

    def test_box_that_wraps_past_ra_0_is_two_requests(self, monkeypatch):
        calls = []
        monkeypatch.setattr(requests, "get", lambda url, params=None, **k: calls.append(params) or _Resp(self._viewer_fits()))
        t = desi._tractor_viewer("ls_dr10", 0.001, 2.2, 30.0, timeout=5)
        assert len(calls) == 2 and len(t) == 6
        assert float(calls[0]["rahi"]) == 360.0 and float(calls[1]["ralo"]) == 0.0


# --------------------------------------------------------------------------- hst: CANDELS and UVCANDELS


class TestMosaicUrl:
    ROOT = "https://archive.stsci.edu/pub/hlsp/candels/"

    def test_flat_layout_fields(self):
        assert hst.mosaic_url("cosmos", "f606w") == (
            self.ROOT + "cosmos/cos-tot/v1.0/hlsp_candels_hst_acs_cos-tot_f606w_v1.0_drz.fits")
        assert hst.mosaic_url("goods-s", "f105w", "exp") == (
            self.ROOT + "goods-s/gs-tot/v1.0/hlsp_candels_hst_wfc3_gs-tot_f105w_v1.0_exp.fits")
        assert hst.mosaic_url("uds", "f160w").endswith("uds/uds-tot/v1.0/hlsp_candels_hst_wfc3_uds-tot_f160w_v1.0_drz.fits")

    def test_split_layout_fields(self):
        assert hst.mosaic_url("egs", "f606w") == (
            self.ROOT + "egs/egs-tot/v1.0/30mas-acs/hlsp_candels_hst_acs_egs-tot-30mas_f606w_v1.0_drz.fits")
        assert hst.mosaic_url("egs", "f606w", acs_scale="60mas") == (
            self.ROOT + "egs/egs-tot/v1.0/60mas-all/hlsp_candels_hst_acs_egs-tot-60mas_f606w_v1.0_drz.fits")
        assert hst.mosaic_url("goods-n", "f160w") == (
            self.ROOT + "goods-n/gn-tot/v1.0/60mas-all/hlsp_candels_hst_wfc3_gn-tot-60mas_f160w_v1.0_drz.fits")

    @pytest.mark.parametrize("args", [("mars", "f606w"), ("egs", "f850lp"), ("cosmos", "f105w"), ("cosmos", "r")])
    def test_unknown_field_or_band(self, args):
        with pytest.raises(ValueError):
            hst.mosaic_url(*args)

    def test_unknown_kind_and_scale(self):
        with pytest.raises(ValueError, match="kind"):
            hst.mosaic_url("cosmos", "f606w", kind="foo")
        with pytest.raises(ValueError, match="acs_scale"):
            hst.mosaic_url("egs", "f606w", acs_scale="10mas")

    def test_every_field_lists_only_buildable_bands(self):
        for field, bands in hst.list_fields().items():
            for band in bands:
                root = hst.UVCANDELS_ROOT + field if band == "f435w" else self.ROOT + FIELD_DIR[field]   # F435W is UVCANDELS
                assert hst.mosaic_url(field, band).startswith(root)


FIELD_DIR = {"cosmos": "cosmos/cos-tot", "uds": "uds/uds-tot", "egs": "egs/egs-tot",
             "goods-n": "goods-n/gn-tot", "goods-s": "goods-s/gs-tot"}


def _mosaic_header(nx, ny, scale_arcsec=0.03, extra=None, rotation_deg=0.0):
    hdr = fits.Header()
    phi = np.radians(rotation_deg)
    hdr["SIMPLE"], hdr["BITPIX"], hdr["NAXIS"], hdr["NAXIS1"], hdr["NAXIS2"] = True, -32, 2, nx, ny
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    hdr["CRVAL1"], hdr["CRVAL2"], hdr["CRPIX1"], hdr["CRPIX2"] = 150.0, 2.0, nx / 2 + 0.5, ny / 2 + 0.5
    s = scale_arcsec / 3600
    hdr["CD1_1"], hdr["CD1_2"] = -s * np.cos(phi), s * np.sin(phi)       # +y axis at PA = rotation_deg, east of north
    hdr["CD2_1"], hdr["CD2_2"] = s * np.sin(phi), s * np.cos(phi)
    hdr["PHOTFLAM"], hdr["PHOTPLAM"] = 7.0e-20, 6000.0
    for k, v in (extra or {}).items():
        hdr[k] = v
    return hdr


class TestCelestialWcs:
    def test_distortion_keywords_are_ignored(self):
        extra = {"CPDIS1": "Lookup", "DP1": "EXTVER: 1", "D2IMDIS1": "Lookup", "A_ORDER": 2, "A_0_2": 1e-3,
                 "B_ORDER": 2, "AP_ORDER": 2, "BP_ORDER": 2}
        wcs = hst._celestial_wcs(_mosaic_header(100, 80, extra=extra))
        assert wcs.sip is None
        ra, dec = wcs.pixel_to_world_values(49.5, 39.5)         # CRPIX is 1-based: (50.5, 40.5)
        assert ra == pytest.approx(150.0, abs=1e-6) and dec == pytest.approx(2.0, abs=1e-6)


class _Server:
    """Serves one synthetic mosaic over fake HTTP with byte ranges, counting requests.

    A request for several ranges is answered as multipart/byteranges, like MAST. `multi=False`
    answers it with the whole file (200), as servers without multi-range support do; `coalesce`
    merges the ranges into one part spanning them; `max_ranges` answers 200 above that many
    ranges (Apache's MaxRanges).
    """

    def __init__(self, nx=200, ny=120, header_extra=None, rotation_deg=0.0, multi=True, coalesce=False, max_ranges=None):
        yy, xx = np.indices((ny, nx))
        self.data = (xx + 1000 * yy).astype(">f4")                       # every pixel value tells its position
        hdr = _mosaic_header(nx, ny, extra=header_extra, rotation_deg=rotation_deg)
        buf = io.BytesIO()
        fits.PrimaryHDU(self.data.astype(np.float32), header=hdr).writeto(buf)
        self.blob, self.nx, self.ny, self.requests = buf.getvalue(), nx, ny, []
        self.multi, self.coalesce, self.max_ranges = multi, coalesce, max_ranges

    def get(self, url, headers=None, timeout=None, **kw):
        rng = (headers or {}).get("Range", "")
        ranges = [tuple(int(v) for v in part.split("-")) for part in rng.removeprefix("bytes=").split(",")]
        self.requests.append(ranges if len(ranges) > 1 else ranges[0])
        if len(ranges) == 1:
            lo, hi = ranges[0]
            return _Resp(self.blob[lo:hi + 1], 206)
        if not self.multi or (self.max_ranges and len(ranges) > self.max_ranges):
            return _Resp(self.blob, 200)
        if self.coalesce:
            ranges = [(ranges[0][0], ranges[-1][1])]
        body = b"".join(b"\r\n--BOUNDARY\r\nContent-Type: application/octet-stream\r\n"
                        + f"Content-Range: bytes {lo}-{hi}/{len(self.blob)}\r\n\r\n".encode() + self.blob[lo:hi + 1]
                        for lo, hi in ranges) + b"\r\n--BOUNDARY--\r\n"
        return _Resp(body, 206, {"Content-Type": "multipart/byteranges; boundary=BOUNDARY"})

    def pixel_bytes(self):
        """Bytes of image data requested after the header read."""
        return sum(hi - lo + 1 for r in self.requests[1:] for lo, hi in (r if isinstance(r, list) else [r]))


@pytest.fixture
def server(monkeypatch):
    srv = _Server(header_extra={"CPDIS1": "Lookup", "A_ORDER": 2, "A_0_2": 1e-3})
    monkeypatch.setattr(requests, "get", srv.get)
    return srv


class TestFetchCutout:
    def test_cutout_has_the_right_pixels_wcs_and_zero_point(self, server):
        # a 3" x 1.8" patch = 100 x 60 px of 0.03" at the mosaic centre
        data, wcs, zp, hdr = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")
        assert data.shape == (60, 100)
        x0, y0 = int(data[0, 0] % 1000), int(data[0, 0] // 1000)       # pixel values encode their position
        assert abs(x0 - 50) <= 1 and abs(y0 - 30) <= 1                   # centred on the target, to a pixel
        assert data[-1, -1] == pytest.approx(x0 + 99 + 1000 * (y0 + 59))
        assert zp == pytest.approx(-2.5 * np.log10(7.0e-20) - 5 * np.log10(6000.0) - 2.408)
        cx, cy = wcs.world_to_pixel_values(150.0, 2.0)
        assert cx == pytest.approx(49.5, abs=1.0) and cy == pytest.approx(29.5, abs=1.0)

    def test_only_the_needed_pixels_are_requested(self, server):
        hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")
        assert server.requests[0][0] == 0                                    # the header
        assert server.pixel_bytes() == 60 * 100 * 4                         # 60 rows of 100 columns, not full width

    def test_rows_are_requested_in_batches(self, server, monkeypatch):
        monkeypatch.setattr(hst, "_RANGES_PER_REQUEST", 16)
        data, *_ = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")
        assert [len(r) for r in server.requests[1:]] == [16, 16, 16, 12]
        assert data[-1, -1] == pytest.approx(data[0, 0] + 99 + 1000 * 59)

    @pytest.mark.parametrize("kw", [dict(multi=False), dict(max_ranges=10)], ids=["no-multirange", "too-many-ranges"])
    def test_server_without_multirange_falls_back_to_whole_rows(self, monkeypatch, kw):
        srv = _Server(**kw)
        monkeypatch.setattr(requests, "get", srv.get)
        data, *_ = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")
        x0, y0 = int(data[0, 0] % 1000), int(data[0, 0] // 1000)
        assert data.shape == (60, 100) and data[-1, -1] == pytest.approx(x0 + 99 + 1000 * (y0 + 59))
        lo, hi = srv.requests[-1]
        assert hi - lo + 1 == 60 * srv.nx * 4                                # then one whole-row read

    def test_coalesced_ranges_are_cut_apart(self, monkeypatch):
        srv = _Server(coalesce=True)
        monkeypatch.setattr(requests, "get", srv.get)
        data, *_ = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")
        x0, y0 = int(data[0, 0] % 1000), int(data[0, 0] // 1000)
        assert np.array_equal(data, srv.data[y0:y0 + 60, x0:x0 + 100])

    def test_cache_round_trip_needs_no_network(self, server, tmp_path, monkeypatch):
        d1, _, zp1, _ = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", cache_dir=str(tmp_path))
        monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("network used"))
        d2, _, zp2, _ = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", cache_dir=str(tmp_path))
        np.testing.assert_array_equal(d1, d2)
        assert zp1 == zp2

    def test_cosmos_cache_names_are_unchanged(self, server, tmp_path):
        hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", cache_dir=str(tmp_path))
        hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", cache_dir=str(tmp_path), kind="exp")
        names = sorted(p.name for p in tmp_path.iterdir())
        assert names == ["candels_cos_f606w_150.00000_+2.00000_3.0x1.8.fits",
                         "candels_cos_f606w_exp_150.00000_+2.00000_3.0x1.8.fits"]

    def test_exposure_maps_have_no_zero_point(self, server):
        data, _, zp, hdr = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", kind="exp")
        assert hdr["BUNIT"] == "s" and np.isnan(zp)      # an exposure map has no zero point
        assert data.shape == (60, 100)

    def test_outside_the_mosaic_raises(self, server):
        with pytest.raises(ValueError, match="outside"):
            hst.fetch_candels_cutout(150.0 + 10 / 3600, 2.0, 3.0, 1.8, "f606w")
        with pytest.raises(ValueError, match="far from"):
            hst.fetch_candels_cutout(10.0, -80.0, 3.0, 1.8, "f606w")

    def test_download_cap(self, server):
        with pytest.raises(ValueError, match="max_download_mb"):
            hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", max_download_mb=0.001)

    def test_mostly_empty_patch_warns(self, monkeypatch):
        srv = _Server()
        srv.data[:] = 0.0
        hdr = _mosaic_header(srv.nx, srv.ny)
        buf = io.BytesIO()
        fits.PrimaryHDU(srv.data.astype(np.float32), header=hdr).writeto(buf)
        srv.blob = buf.getvalue()
        monkeypatch.setattr(requests, "get", srv.get)
        with pytest.warns(UserWarning, match="empty"):
            hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")

    def test_missing_mosaic_is_a_clear_error(self, monkeypatch):
        monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(b"", 404))
        with pytest.raises(ValueError, match="no such mosaic"):
            hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w", kind="exp")

    def test_mosaic_info(self, server):
        info = hst.mosaic_info("cosmos", "f606w")
        assert (info["nx"], info["ny"]) == (server.nx, server.ny)
        assert info["pixel_scale_arcsec"] == pytest.approx(0.03, rel=1e-6)
        assert info["centre_ra"] == pytest.approx(150.0, abs=1e-3) and info["centre_dec"] == pytest.approx(2.0, abs=1e-3)


class TestGetRetries:
    """get_with_retry: retry connection errors, timeouts and 5xx; never a 404."""

    @pytest.fixture(autouse=True)
    def _no_sleep(self, monkeypatch):
        monkeypatch.setattr(_common.time, "sleep", lambda s: None)

    def _flaky(self, monkeypatch, outcomes):
        calls = []

        def get(url, headers=None, timeout=None, **kw):
            calls.append(url)
            out = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
            if isinstance(out, Exception):
                raise out
            return _Resp(b"ok", out)

        monkeypatch.setattr(requests, "get", get)
        return calls

    def test_recovers_from_connection_errors(self, monkeypatch):
        calls = self._flaky(monkeypatch, [requests.ConnectionError("refused"), requests.Timeout("slow"), 200])
        assert _common.get_with_retry("u").content == b"ok" and len(calls) == 3

    def test_retries_server_errors_but_not_a_missing_file(self, monkeypatch):
        calls = self._flaky(monkeypatch, [503, 200])
        assert _common.get_with_retry("u").status_code == 200 and len(calls) == 2
        calls = self._flaky(monkeypatch, [404])
        assert _common.get_with_retry("u").status_code == 404 and len(calls) == 1

    def test_gives_up_after_the_attempts(self, monkeypatch):
        calls = self._flaky(monkeypatch, [requests.ConnectionError("down")])
        with pytest.raises(requests.ConnectionError):
            _common.get_with_retry("u", attempts=3)
        assert len(calls) == 3
        calls = self._flaky(monkeypatch, [502])
        assert _common.get_with_retry("u", attempts=2).status_code == 502 and len(calls) == 2   # the caller sees the last answer

    def test_a_flaky_archive_does_not_stop_a_cutout(self, server, monkeypatch):
        real, state = requests.get, {"n": 0}

        def flaky(*a, **k):
            state["n"] += 1
            if state["n"] in (1, 3):
                raise requests.ConnectionError("refused")
            return real(*a, **k)

        monkeypatch.setattr(requests, "get", flaky)
        monkeypatch.setattr(_common.time, "sleep", lambda s: None)
        data, *_ = hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")
        assert data.shape == (60, 100) and state["n"] >= 4


class TestRotation:
    def test_mosaic_info_reports_the_rotation(self, monkeypatch):
        for phi in (0.0, 30.0, -49.7):
            srv = _Server(rotation_deg=phi)
            monkeypatch.setattr(requests, "get", srv.get)
            assert hst.mosaic_info("egs", "f606w")["rotation_deg"] == pytest.approx(phi, abs=1e-6)

    def test_bounding_cutout_size(self):
        assert hst.bounding_cutout_size(50.0, 30.0, 0.0) == pytest.approx((50.0, 30.0))
        assert hst.bounding_cutout_size(50.0, 30.0, 90.0) == pytest.approx((30.0, 50.0))
        assert hst.bounding_cutout_size(50.0, 30.0, -90.0) == pytest.approx((30.0, 50.0))
        w, h = hst.bounding_cutout_size(50.0, 30.0, 45.0)
        assert w == pytest.approx(h) and w == pytest.approx(80.0 / np.sqrt(2.0))

    def test_the_bounding_cutout_really_contains_a_rotated_frame(self):
        # corners of a north-up 50x30 rectangle, expressed in the axes of a mosaic rotated by phi
        w, h = 50.0, 30.0
        for phi in (0.0, 20.0, -49.7, 90.0):
            c, s = np.cos(np.radians(phi)), np.sin(np.radians(phi))
            corners = np.array([(sx * w / 2, sy * h / 2) for sx in (-1, 1) for sy in (-1, 1)])
            x = corners[:, 0] * c + corners[:, 1] * s
            y = -corners[:, 0] * s + corners[:, 1] * c
            bw, bh = hst.bounding_cutout_size(w, h, phi)
            assert abs(x).max() == pytest.approx(bw / 2) and abs(y).max() == pytest.approx(bh / 2)


# --------------------------------------------------------------------------- hst: GOODS


class TestGoodsUrls:
    def test_tile_urls(self):
        assert hst.goods_tile_url("goods-s", "f435w", "sect23") == hst.GOODS_ROOT + "h_sb_sect23_v2.0_drz_img.fits"
        assert hst.goods_tile_url("goods-n", "f775w", "sect11", "wht") == hst.GOODS_ROOT + "h_ni_sect11_v2.0_wht_img.fits"
        assert hst.goods_tile_url("GOODS-S", "F850LP", "sect45").endswith("h_sz_sect45_v2.0_drz_img.fits")

    @pytest.mark.parametrize("args", [("cosmos", "f606w"), ("goods-s", "f814w"), ("goods-s", "f606w", "exp")])
    def test_bad_field_band_or_kind(self, args):
        with pytest.raises(ValueError):
            hst.goods_tile_url(args[0], args[1], "sect11", *args[2:])

    def test_the_documented_calibration_is_complete(self):
        assert set(hst.GOODS_ZP_AB) == set(hst.GOODS_BANDS)
        for field in hst.GOODS_FIELDS:
            assert set(hst.GOODS_TYPICAL_EXPOSURE_S[field]) == set(hst.GOODS_BANDS)

    def test_list_sections_reads_the_archive_listing(self, monkeypatch):
        hst.list_goods_sections.cache_clear()
        page = ('<a href="h_sb_sect11_v2.0_drz_img.fits">x</a><a href="h_sb_sect12_v2.0_drz_img.fits">x</a>'
                '<a href="h_sb_sect12_v2.0_wht_img.fits">x</a><a href="h_nb_sect13_v2.0_drz_img.fits">x</a>')
        monkeypatch.setattr(hst, "get_with_retry", lambda url, **k: _Resp(page.encode(), 200))
        monkeypatch.setattr(_Resp, "text", property(lambda self: self.content.decode()), raising=False)
        assert hst.list_goods_sections("goods-s", "f435w") == ("sect11", "sect12")
        hst.list_goods_sections.cache_clear()


class TestGoodsTiles:
    """Two contiguous 8192-pixel tiles stacked in y on one pixel grid, as in the GOODS release."""

    @pytest.fixture(autouse=True)
    def _tiles(self, monkeypatch):
        hst.list_goods_sections.cache_clear()
        hst._goods_tile_geometry.cache_clear()
        from astropy.wcs import WCS

        def geometry(field, band, section):
            w = WCS(naxis=2)
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            w.wcs.crval = [53.0, -27.8]
            w.wcs.cd = [[-0.03 / 3600, 0], [0, 0.03 / 3600]]
            w.wcs.crpix = [4096.5, 4096.5 - (8192 if section == "sect12" else 0)]      # sect12 lies one tile north of sect11
            return 8192, 8192, w

        monkeypatch.setattr(hst, "list_goods_sections", lambda field, band: ("sect11", "sect12"))
        monkeypatch.setattr(hst, "_goods_tile_geometry", geometry)

    def test_the_tile_containing_a_patch(self):
        assert hst.find_goods_tile("goods-s", "f606w", 53.0, -27.8, 180.0, 180.0) == "sect11"        # centre of sect11
        dec_north = -27.8 + 8192 * 0.03 / 3600                                                 # centre of sect12
        assert hst.find_goods_tile("goods-s", "f606w", 53.0, dec_north, 180.0, 180.0) == "sect12"

    def test_a_patch_across_a_tile_boundary_is_refused(self):
        dec_edge = -27.8 + 4096 * 0.03 / 3600                                                  # the boundary between the tiles
        with pytest.raises(ValueError, match="crosses the boundary"):
            hst.find_goods_tile("goods-s", "f606w", 53.0, dec_edge, 180.0, 180.0)

    def test_a_patch_outside_the_mosaic_is_refused(self):
        with pytest.raises(ValueError, match="outside"):
            hst.find_goods_tile("goods-s", "f606w", 10.0, 40.0, 180.0, 180.0)


class TestGoodsCutout:
    @pytest.fixture
    def tile_server(self, monkeypatch):
        hst.list_goods_sections.cache_clear()
        hst._goods_tile_geometry.cache_clear()
        srv = _Server(nx=200, ny=120)
        monkeypatch.setattr(requests, "get", srv.get)
        monkeypatch.setattr(hst, "list_goods_sections", lambda field, band: ("sect11",))
        return srv

    def test_cutout_values_zero_point_and_cache_name(self, tile_server, tmp_path):
        data, wcs, zp, hdr = hst.fetch_goods_cutout(150.0, 2.0, 3.0, 1.8, "f435w", field="goods-s", cache_dir=str(tmp_path))
        assert data.shape == (60, 100) and zp == hst.GOODS_ZP_AB["f435w"] == pytest.approx(25.673)
        assert hdr["BAND"] == "F435W" and hdr["BUNIT"] == "ELECTRONS/S"
        assert [p.name for p in tmp_path.iterdir()] == ["goods_s_f435w_150.00000_+2.00000_3.0x1.8.fits"]
        again = hst.fetch_goods_cutout(150.0, 2.0, 3.0, 1.8, "f435w", field="goods-s", cache_dir=str(tmp_path))
        np.testing.assert_array_equal(again[0], data)

    def test_weight_maps_have_no_zero_point(self, tile_server):
        _, _, zp, hdr = hst.fetch_goods_cutout(150.0, 2.0, 3.0, 1.8, "f606w", field="goods-n", kind="wht")
        assert np.isnan(zp) and hdr["FIELD"] == "goods-n"


class TestCutoutFromUrl:
    def test_the_shared_core_returns_pixels_and_a_cutout_wcs(self, monkeypatch):
        srv = _Server()
        monkeypatch.setattr(requests, "get", srv.get)
        data, wcs, header = hst.cutout_from_url("http://x/y.fits", 150.0, 2.0, 3.0, 1.8, label="a test mosaic")
        assert data.shape == (60, 100) and data.dtype == np.float32 and header["NAXIS1"] == srv.nx
        cx, cy = wcs.world_to_pixel_values(150.0, 2.0)
        assert cx == pytest.approx(49.5, abs=1.0) and cy == pytest.approx(29.5, abs=1.0)
        with pytest.raises(ValueError, match="a test mosaic"):
            hst.cutout_from_url("http://x/y.fits", 150.0 + 10 / 3600, 2.0, 3.0, 1.8, label="a test mosaic")


def test_no_unexpected_warnings_on_a_normal_cutout(server):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hst.fetch_candels_cutout(150.0, 2.0, 3.0, 1.8, "f606w")


class TestUvcandelsF435w:
    def test_urls(self):
        base = "https://archive.stsci.edu/hlsps/uvcandels/"
        assert hst.mosaic_url("cosmos", "f435w") == base + "cosmos/hlsp_uvcandels_hst_acs-wfc_cosmos-30mas_f435w_v1.0_sci.fits"
        assert hst.mosaic_url("egs", "f435w", "wht", "60mas") == base + "egs/hlsp_uvcandels_hst_acs-wfc_egs-60mas_f435w_v1.0_wht.fits"
        assert hst.mosaic_url("cosmos", "f435w", "rms").endswith("_f435w_v1.0_rms.fits")

    def test_no_exposure_map_and_only_two_fields(self):
        with pytest.raises(ValueError, match="no exposure map"):
            hst.mosaic_url("cosmos", "f435w", "exp")
        with pytest.raises(ValueError, match="no f435w"):
            hst.mosaic_url("uds", "f435w")
        assert "f435w" in hst.list_fields()["cosmos"] and "f435w" in hst.list_fields()["egs"]

    def test_candels_urls_unchanged(self):
        assert hst.mosaic_url("cosmos", "f814w").endswith("cos-tot_f814w_v1.0_drz.fits")


class TestMaskToSources:
    def test_keeps_the_blob_and_zeroes_the_noise(self):
        rng = np.random.default_rng(0)
        data = rng.normal(0.0, 1.0, (200, 200))
        yy, xx = np.mgrid[:200, :200]
        data += 20.0 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 6.0**2))
        out = from_image.mask_to_sources(data)
        assert out[100, 100] == data[100, 100]                       # the source is kept as it is, noise included
        assert np.all(out[:30] == 0) and np.all(out[:, :30] == 0)    # far from it everything is zero
        assert out.shape == data.shape

    def test_pure_noise_becomes_empty(self):
        out = from_image.mask_to_sources(np.random.default_rng(1).normal(0.0, 1.0, (150, 150)))
        assert np.count_nonzero(out) == 0


# --------------------------------------------------------------------------- 3D-HST, matching, DESI spectra


def _fits_bytes(table):
    buf = io.BytesIO()
    table.write(buf, format="fits")
    return buf.getvalue()


def test_threedhst_urls():
    base = "https://archive.stsci.edu/missions/hlsp/3d-hst/RELEASE_V4.0/Photometry/"
    assert hst.threedhst_url("goods-n", "fout") == base + "GOODS-N/goodsn_3dhst.v4.1.cats/Fast/goodsn_3dhst.v4.1.fout.FITS"
    assert hst.threedhst_url("goods-s", "zout").endswith("GOODS-S/goodss_3dhst.v4.1.cats/Eazy/goodss_3dhst.v4.1.zout.FITS")
    assert hst.threedhst_url("goods-n", "cat").endswith("/Catalog/goodsn_3dhst.v4.1.cat.FITS")
    with pytest.raises(ValueError, match="field"):
        hst.threedhst_url("cosmos", "cat")
    with pytest.raises(ValueError, match="part"):
        hst.threedhst_url("goods-n", "pz")


def test_fetch_3dhst_joins_the_three_catalogs_and_caches(tmp_path, monkeypatch):
    ids = np.array([3, 1, 2])
    parts = {
        "cat": Table({"id": ids, "ra": [10.0, 10.1, 10.2], "dec": [5.0, 5.1, 5.2], "z_spec": [-1.0, 0.5, 1.0], "star_flag": [0, 0, 1], "extra": [1, 2, 3]}),
        "zout": Table({"id": ids, "z_peak": [0.9, 0.52, 1.1]}),
        "fout": Table({"id": ids, "lmass": [9.0, 10.0, 11.0], "lsfr": [0.1, -99.0, 1.0]}),
    }
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        part = url.rsplit(".", 2)[-2]
        return SimpleNamespace(content=_fits_bytes(parts[part]))

    monkeypatch.setattr(hst, "get_with_retry", fake_get)
    out = hst.fetch_3dhst("goods-n", cache_dir=str(tmp_path))
    assert out.colnames == ["id", "ra", "dec", "z_spec", "star_flag", "z_peak", "lmass", "lsfr"]
    assert list(out["id"]) == [1, 2, 3]
    assert out["lmass"][0] == 10.0 and out["z_peak"][2] == 0.9
    assert len(calls) == 3
    again = hst.fetch_3dhst("goods-n", cache_dir=str(tmp_path))          # from the cache: no new download
    assert len(calls) == 3 and len(again) == 3


def test_match_catalog_limits_the_separation():
    table = Table({"ra": [10.0, 10.0, 11.0], "dec": [5.0, 5.001, 5.0]})
    idx, sep = match_catalog([10.0, 10.00005, 12.0], [5.0004, 5.0, 5.0], table, max_sep_arcsec=1.5)
    assert list(idx) == [0, 0, -1]
    assert sep[0] == pytest.approx(1.44, abs=0.02) and sep[2] > 1000


class _FakeSparcl:
    def __init__(self, records):
        self.records, self.find_args = records, None

    def find(self, outfields, constraints, limit):
        self.find_args = constraints
        return SimpleNamespace(records=self.records)

    def retrieve(self, uuid_list, include, dataset_list):
        assert uuid_list == ["abc"] and dataset_list == ["DESI-DR1"]
        return SimpleNamespace(records=[{"wavelength": [4000.0, 4001.0], "flux": [1.0, 2.0], "ivar": [1.0, 1.0], "model": [1.5, 1.5]}])


def _record(targetid, ra, dec, spectype="GALAXY", z=0.5):
    return {"sparcl_id": f"id{targetid}", "targetid": targetid, "ra": ra, "dec": dec, "redshift": z, "redshift_err": 1e-4, "spectype": spectype}


def test_galaxy_spectra_filters_dedupes_and_sorts(monkeypatch):
    fake = _FakeSparcl([_record(1, 10.001, 5.0), _record(1, 10.001, 5.0), _record(2, 10.0002, 5.0), _record(3, 10.0, 5.0, "STAR"),
                        _record(4, 10.05, 5.0)])
    monkeypatch.setattr(desi, "_sparcl", lambda: fake)
    out = desi.galaxy_spectra(10.0, 5.0, 10.0)
    assert list(out["targetid"]) == [2, 1]                       # nearest first; the duplicate, the star and the target 180" away are gone
    assert out["sep_arcsec"][0] < out["sep_arcsec"][1] <= 10.0
    assert fake.find_args["data_release"] == ["DESI-DR1"]


def test_galaxy_spectra_empty(monkeypatch):
    monkeypatch.setattr(desi, "_sparcl", lambda: _FakeSparcl([]))
    out = desi.galaxy_spectra(10.0, 5.0, 10.0)
    assert len(out) == 0 and "sep_arcsec" in out.colnames


def test_spectrum_returns_arrays(monkeypatch):
    monkeypatch.setattr(desi, "_sparcl", lambda: _FakeSparcl([]))
    wave, flux, ivar, model = desi.spectrum("abc")
    assert wave.tolist() == [4000.0, 4001.0] and flux.tolist() == [1.0, 2.0] and model.tolist() == [1.5, 1.5]


def test_missing_sparcl_client_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sparcl", None)
    monkeypatch.setitem(sys.modules, "sparcl.client", None)
    with pytest.raises(ImportError, match="sparclclient"):
        desi._sparcl()


def test_desi_exposure_time_sums_the_ccds_that_cover_the_position(tmp_path, monkeypatch):
    """Two r CCDs and one g CCD cover the point, a third r CCD lies elsewhere."""
    bricks = Table({"BRICKNAME": ["1893p622", "1896p622"], "RA1": [189.1, 189.4], "RA2": [189.4, 189.7],
                    "DEC1": [62.125, 62.125], "DEC2": [62.375, 62.375]})
    s = 0.262 / 3600
    ccds = Table({"filter": ["r", "r", "g", "r"], "exptime": [90.0, 120.0, 100.0, 80.0],
                  "crval1": [189.19, 189.2, 189.19, 190.5], "crval2": [62.2] * 4, "crpix1": [500.0] * 4,
                  "crpix2": [500.0] * 4, "cd1_1": [-s] * 4, "cd1_2": [0.0] * 4, "cd2_1": [0.0] * 4,
                  "cd2_2": [s] * 4, "width": [1000] * 4, "height": [1000] * 4})
    urls = []

    def fake_get(url, **k):
        urls.append(url)
        buf = io.BytesIO()
        (bricks if url == desi.BRICKS_URL else ccds).write(buf, format="fits")
        return SimpleNamespace(content=buf.getvalue(), raise_for_status=lambda: None)

    monkeypatch.setattr(desi, "get_with_retry", fake_get)
    assert desi.imaging_region(189.19, 62.2) == "north" and desi.imaging_region(150.1, 2.2) == "south"
    assert desi.brick_name(189.19, 62.2, cache_dir=tmp_path) == "1893p622"
    assert desi.exposure_time(189.19, 62.2, "r", cache_dir=tmp_path) == 210.0
    assert desi.exposure_time(189.19, 62.2, "g", cache_dir=tmp_path) == 100.0
    assert desi.exposure_time(189.19, 62.2, "z", cache_dir=tmp_path) == 0.0
    assert urls[1].endswith("dr9/north/coadd/189/1893p622/legacysurvey-1893p622-ccds.fits")
    assert len(urls) == 2                                   # the brick table and the CCD list, each once
    with pytest.raises(ValueError, match="no Legacy Surveys brick"):
        desi.brick_name(10.0, 62.2, cache_dir=tmp_path)
