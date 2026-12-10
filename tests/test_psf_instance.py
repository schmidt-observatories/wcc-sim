"""A PSF instance as input.

The focus route (focus=0/1/2) and the PSF route (psf=<wcc_etc PSFSource>)
must give identical results for the same PSF; focus= and psf= are mutually
exclusive; the PSF is recorded in the metadata (PSFSRC, PSFKEY) and wcc_phot
refuses to fit a model PSF it cannot rebuild from FOCUS.
"""

import os
import warnings

import numpy as np
import pytest
from astropy.io import fits
from wcc_etc import AiryPSF, DefocusPSF, PolychromaticPSF
from wcc_etc.psfsim import CustomPSF

from tests.conftest import DEC0, RA0
from tests.test_observation import component, frame
from wcc_sim.chromatic import effective_psf_for_spt
from wcc_sim.detectors import make_base_simulation
from wcc_sim.observation import WCCObservation
from wcc_sim.psf import (
    check_psf_for, default_stamp, has_wavelength_model, make_psf_source, psf_focus,
    psf_key, render_oversampled_psf, render_psf, resolve_psf,
)

SF = "zwo:r"


@pytest.fixture(scope="module")
def sim():
    return make_base_simulation(SF)


@pytest.fixture(scope="module")
def airy_array(sim):
    """An in-focus PSF on a fine grid (oversample 11, 129 px), for CustomPSF."""
    return render_psf(sim, AiryPSF(), oversample=11, stamp_npix=129)


def custom_psf(sim, arr, scaling):
    kw = {}
    if scaling == "waves":
        kw = dict(ref_wavelength_m=float(sim.sensor.wavelength.to("m").value),
                  ref_fnum=float(sim.telescope.f_num))
    return CustomPSF(arr, float(sim.sensor.pixel_size.value) / 11,
                     wavelength_scaling=scaling, **kw)


def field(canned_catalog, **kw):
    from wcc_sim import simulate_field

    kw.setdefault("sensorfilter", SF)
    return simulate_field(RA0, DEC0, catalog=canned_catalog, shape=(128, 128),
                          stamp_npix=33, seed=42, **kw)


def observe(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WCCObservation(component(), frame(), **kw).expose(exptime=60.0, seed=3)


# --- PSF helpers in psf.py ------------------------------------------------- #

@pytest.mark.parametrize("focus", [0, 1, 2])
def test_render_psf_equals_focus_route(sim, focus):
    a = render_oversampled_psf(sim, focus, oversample=3, stamp_npix=65)
    b = render_psf(sim, make_psf_source(focus), oversample=3, stamp_npix=65)
    assert np.array_equal(a, b)


def test_render_psf_of_default_psf_is_focus_0(sim):
    assert np.array_equal(render_psf(sim, sim.default_psf, oversample=3, stamp_npix=33),
                          render_oversampled_psf(sim, 0, oversample=3, stamp_npix=33))


def test_psf_properties(sim, airy_array):
    airy, d1, d2 = (make_psf_source(f) for f in (0, 1, 2))
    waves, fixed = custom_psf(sim, airy_array, "waves"), custom_psf(sim, airy_array, "none")
    assert [default_stamp(p) for p in (airy, d1, d2, waves)] == [129, 257, 257, 129]
    assert [psf_focus(p) for p in (airy, d1, d2, waves)] == [0, 1, 2, 0]
    assert has_wavelength_model(airy) and has_wavelength_model(waves)
    assert not has_wavelength_model(d1) and not has_wavelength_model(fixed)
    assert not has_wavelength_model(PolychromaticPSF([6e-7], [1.0], base=AiryPSF()))


class StampPSF(CustomPSF):
    """A CustomPSF that reports its own stamp (default_stamp_px) and records the contexts."""

    def __init__(self, *args, stamp=201, **kw):
        super().__init__(*args, **kw)
        self.stamp, self.seen = stamp, []

    def default_stamp_px(self, ctx):
        self.seen.append(ctx)
        return self.stamp


def stamp_psf(sim, arr, stamp):
    return StampPSF(arr, float(sim.sensor.pixel_size.value) / 11, wavelength_scaling="none",
                    stamp=stamp)


def test_default_stamp_asks_the_psf(sim, airy_array):
    p = stamp_psf(sim, airy_array, 201)
    assert default_stamp(p) == 129 and p.seen == []         # without sim: the table
    assert default_stamp(p, sim) == 201
    ctx = p.seen[-1]                                        # detector pitch, table npix as hint
    assert ctx.npix == 129
    assert ctx.pixel_size_um == pytest.approx(float(sim.sensor.pixel_size.value))
    assert ctx.wavelength_m == pytest.approx(float(sim.sensor.wavelength.to("m").value))
    default_stamp(p, sim, jitter_sigma_mas=3.0, wavelength_nm=650.0)
    assert p.seen[-1].jitter_sigma_mas == 3.0
    assert p.seen[-1].wavelength_m == pytest.approx(6.5e-7, rel=1e-15)
    for bad in (200, 0, -3, 201.0, True, None):
        p.stamp = bad
        with pytest.raises(ValueError, match="positive odd integer"):
            default_stamp(p, sim)


def test_render_psf_uses_the_psf_stamp(sim, airy_array):
    out = render_psf(sim, stamp_psf(sim, airy_array, 33), oversample=3)
    assert out.shape == (99, 99)


def test_entry_points_use_the_psf_stamp(canned_catalog, sim, airy_array):
    from wcc_sim import simulate_field

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs = WCCObservation(component(), frame(), psf=stamp_psf(sim, airy_array, 33))
        assert obs.stamp_npix == 33
        assert WCCObservation(component(), frame(), psf=stamp_psf(sim, airy_array, 33),
                              stamp_npix=65).stamp_npix == 65       # override wins
        f = simulate_field(RA0, DEC0, sensorfilter=SF, catalog=canned_catalog,
                           shape=(128, 128), seed=42, psf=stamp_psf(sim, airy_array, 33))
    assert f.params["stamp_npix"] == 33


def test_resolve_psf(sim):
    assert resolve_psf(sim) is sim.default_psf
    assert isinstance(resolve_psf(sim, focus=1), DefocusPSF)
    p = AiryPSF()
    assert resolve_psf(sim, psf=p, sensorfilter=SF) is p
    with pytest.raises(ValueError, match="either focus= or psf="):
        resolve_psf(sim, focus=0, psf=p)
    with pytest.raises(TypeError, match="PSFSource"):
        resolve_psf(sim, psf="airy")
    with pytest.raises(ValueError, match="focus must be"):
        resolve_psf(sim, focus=3)


def test_check_psf_for_sensorfilter():
    p = AiryPSF()
    check_psf_for(p, SF)                      # no attribute: passes
    p.sensorfilter = SF
    check_psf_for(p, SF)
    p.sensorfilter = "zwo:halpha2"
    with pytest.raises(ValueError, match="zwo:halpha2"):
        check_psf_for(p, SF)


def test_effective_psf_for_spt_takes_a_psf(sim):
    a = effective_psf_for_spt(sim, SF, "G2V", 0.0, 0, 3, stamp_npix=21, n_nodes=3)
    b = effective_psf_for_spt(sim, SF, "G2V", 0.0, AiryPSF(), 3, stamp_npix=21, n_nodes=3)
    assert b is a                             # same cache_key -> same entry
    c = effective_psf_for_spt(sim, SF, "G2V", 0.0, 1, 3, stamp_npix=21, n_nodes=3)
    assert not np.array_equal(a, c)


# --- psf= in the entry points --------------------------------------- #

@pytest.mark.parametrize("focus", [0, 1, 2])
def test_observation_focus_equals_psf(focus):
    kw = {} if focus == 0 else {"wings": False}
    a = observe(focus=focus, **kw)
    b = observe(psf=make_psf_source(focus), **kw)
    assert np.array_equal(a.image_adu, b.image_adu)
    assert a.params == b.params


@pytest.mark.parametrize("focus", [0, 1, 2])
def test_field_focus_equals_psf(canned_catalog, focus):
    kw = {} if focus == 0 else {"wings": False}
    a = field(canned_catalog, focus=focus, **kw)
    b = field(canned_catalog, psf=make_psf_source(focus), **kw)
    assert np.array_equal(a.image_adu, b.image_adu)
    assert np.array_equal(a.catalog["psf_wavelength_nm"], b.catalog["psf_wavelength_nm"])
    assert a.params == b.params


def test_field_chromatic_default_equals_airy(canned_catalog):
    a = field(canned_catalog, chromatic=True, add_noise=False)
    b = field(canned_catalog, chromatic=True, add_noise=False, psf=AiryPSF())
    assert np.array_equal(a.image_clean, b.image_clean)


def _observe_entry(canned_catalog, **kw):
    return observe(**kw)


@pytest.mark.parametrize("entry", [field, _observe_entry], ids=["simulate_field", "WCCObservation"])
def test_entry_points_reject_bad_psf_arguments(canned_catalog, entry):
    with pytest.raises(ValueError, match="either focus= or psf="):
        entry(canned_catalog, focus=0, psf=AiryPSF())
    with pytest.raises(TypeError, match="PSFSource"):
        entry(canned_catalog, psf="airy")
    p = AiryPSF()
    p.sensorfilter = "zwo:halpha2"
    with pytest.raises(ValueError, match="zwo:halpha2"):
        entry(canned_catalog, psf=p)


def test_observation_custom_psf(sim, airy_array):
    o = observe(psf=custom_psf(sim, airy_array, "waves"))
    assert np.isfinite(o.image_adu).all()
    assert o.params["focus"] == 0 and o.params["stamp_npix"] == 129
    assert o.params["psf_source"] == "CustomPSF"


def test_field_custom_psf_wavelength_model(canned_catalog, sim, airy_array):
    waves = field(canned_catalog, psf=custom_psf(sim, airy_array, "waves"))
    fixed = field(canned_catalog, psf=custom_psf(sim, airy_array, "none"))
    assert len(set(np.round(waves.catalog["psf_wavelength_nm"], 3))) > 1   # per type
    assert len(set(np.round(fixed.catalog["psf_wavelength_nm"], 3))) == 1


# --- metadata ------------------------------------------------------------- #

def test_psf_key_is_readable_and_portable():
    assert psf_key(AiryPSF()) == "('AiryPSF',)"
    key = psf_key(make_psf_source(1))
    assert key.startswith("('DefocusPSF', 4.0,")
    assert os.path.basename(make_psf_source(1).path) in key and os.sep not in key
    assert "np.float" not in key


def test_default_psf_of_defocused_sensor_has_focus_route_key():
    assert psf_key(make_base_simulation("zwo:r+1").default_psf) == psf_key(make_psf_source(1))


def test_psf_cards_in_fits(canned_catalog, tmp_path):
    path = tmp_path / "f.fits"
    f = field(canned_catalog, focus=2, wings=False, output=str(path))
    h = fits.getheader(path, "SCI")
    assert h["PSFSRC"] == "DefocusPSF" == f.params["psf_source"]
    assert h["PSFKEY"] == psf_key(make_psf_source(2)) == f.params["psf_key"]
    assert h["FOCUS"] == 2


def test_chrompsf_records_the_mode_that_ran(canned_catalog):
    assert field(canned_catalog, chromatic=True).params["chromatic"] is True
    # a defocus PSF has no wavelength model: chromatic=True is a passthrough
    assert field(canned_catalog, focus=2, chromatic=True, wings=False).params["chromatic"] is False


# --- wcc_phot refuses a model PSF it cannot rebuild -------------- #

def test_check_model_psf(canned_catalog, sim, airy_array, tmp_path):
    from wcc_phot.geometry import check_model_psf, render_model_psf
    from wcc_phot.io import frame_meta

    path = tmp_path / "airy.fits"
    airy = field(canned_catalog, output=str(path))
    check_model_psf(frame_meta(airy))
    check_model_psf(frame_meta(str(path)))
    with fits.open(path) as hdul:                  # a file without PSFSRC, PSFKEY
        del hdul["SCI"].header["PSFSRC"], hdul["SCI"].header["PSFKEY"]
        old = frame_meta(hdul)
    assert old["psf_key"] is None and old["psf_source"] is None
    check_model_psf(old)
    custom = field(canned_catalog, psf=custom_psf(sim, airy_array, "none"))
    with pytest.raises(ValueError, match="CustomPSF"):
        render_model_psf(frame_meta(custom), oversample=3)


def test_run_photometry_stops_on_a_series_with_another_psf(canned_catalog, sim, airy_array):
    from wcc_phot.pipeline import run_photometry

    airy = field(canned_catalog)
    custom = field(canned_catalog, psf=custom_psf(sim, airy_array, "none"))
    with pytest.raises(ValueError, match="PSFKEY"):
        run_photometry([airy, custom], 0, method="psf")
