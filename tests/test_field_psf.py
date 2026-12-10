"""Field-dependent PSF: plain and position-dependent PSFs through one code path.

A position-dependent PSF is a few fixed members P_j with weights w_j over the sensor;
a plain PSF is the single member (0, psf, 1.0, 1.0) and must render bit-identically.
"""

import numpy as np
import pytest
from wcc_etc import AiryPSF, DefocusPSF
from wcc_etc.psfsim import CustomPSF

from wcc_sim.detectors import DetectorFrame, get_geometry
from wcc_sim.psf import has_wavelength_model
from wcc_sim.wcsutil import build_wcs

SF = "zwo:r"
RA0, DEC0 = 150.0, 2.0


# --- has_wavelength_model accepts follows_wavelength ------------------------------

class _Declares:
    """A PSF-like object that only carries follows_wavelength."""

    def __init__(self, value):
        self.follows_wavelength = value


def test_has_wavelength_model_accepts_follows_wavelength_true_only():
    assert has_wavelength_model(_Declares(True))
    for value in (False, 1, "yes", None):
        assert not has_wavelength_model(_Declares(value))


def test_has_wavelength_model_unchanged_for_existing_psfs():
    arr = np.ones((33, 33)) / 33**2
    assert has_wavelength_model(AiryPSF())
    assert has_wavelength_model(CustomPSF(arr, 0.5, wavelength_scaling="waves",
                                          ref_wavelength_m=6e-7, ref_fnum=10.0))
    assert not has_wavelength_model(CustomPSF(arr, 0.5, wavelength_scaling="none"))
    assert not has_wavelength_model(DefocusPSF.__new__(DefocusPSF))


# --- internal subarray DetectorFrame.subarray --------------------------------------

@pytest.mark.parametrize("shape", [None, (128, 128), (101, 101)])
@pytest.mark.parametrize("pa", [0.0, 33.0])
@pytest.mark.parametrize("offset", [(0.0, 0.0), (2.5, -1.0)])
def test_from_sensor_wcs_unchanged_by_subarray(shape, pa, offset):
    """Centred frames: the WCS equals build_wcs at the pointing, as before the subarray."""
    g = get_geometry(SF)
    f = DetectorFrame.from_sensor(SF, (RA0, DEC0), offset_arcsec=offset, pa=pa, shape=shape)
    expect = build_wcs(f.pointing[0], f.pointing[1], g.plate_scale_mas, pa,
                       (g.ny, g.nx) if shape is None else shape)
    assert f.wcs.to_header().tostring() == expect.to_header().tostring()
    assert f.shape == ((g.ny, g.nx) if shape is None else shape)


def test_subarray_of_a_centred_frame():
    g = get_geometry(SF)
    f = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(401, 401))
    assert f.subarray == ((g.ny - 401) / 2.0, (g.nx - 401) / 2.0, 401, 401)
    full = DetectorFrame.from_sensor(SF, (RA0, DEC0))
    assert full.subarray == (0.0, 0.0, g.ny, g.nx)


def test_frame_larger_than_sensor_has_negative_origin():
    g = get_geometry(SF)
    shape = (g.ny + 3, g.nx + 2)
    f = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=shape)
    assert f.subarray == (-1.5, -1.0, g.ny + 3, g.nx + 2)
    assert list(f.wcs.wcs.crpix) == [(shape[1] + 1) / 2.0, (shape[0] + 1) / 2.0]


@pytest.mark.parametrize("shape", [(10.5, 3), (0, 5), (5,), (3, -2)])
def test_shape_must_be_two_positive_integers(shape):
    with pytest.raises(ValueError, match="positive integers"):
        DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=shape)


@pytest.mark.parametrize("pa", [0.0, 30.0])
def test_window_from_subarray_matches_the_full_frame(pa):
    """A readout window at (200, 3000): frame pixel (i, l) sees the sky of full-frame pixel
    (i + 200, l + 3000); the pointing lies at the sensor centre in frame coordinates."""
    g = get_geometry(SF)
    full = DetectorFrame.from_sensor(SF, (RA0, DEC0), pa=pa)
    win = DetectorFrame._from_subarray(g, SF, (RA0, DEC0), (0.0, 0.0), pa,
                                       (200, 3000, 101, 101))
    assert win.shape == (101, 101) and win.subarray == (200, 3000, 101, 101)
    il = np.array([[0, 0], [100, 0], [0, 100], [37, 64]], dtype=float)
    a = win.wcs.pixel_to_world(il[:, 1], il[:, 0])
    b = full.wcs.pixel_to_world(il[:, 1] + 3000, il[:, 0] + 200)
    assert np.all(a.separation(b).to("mas").value < 1e-6)
    x, y = win.wcs.world_to_pixel(full.wcs.pixel_to_world((g.nx - 1) / 2.0, (g.ny - 1) / 2.0))
    assert x == pytest.approx((g.nx - 1) / 2.0 - 3000, abs=1e-8)
    assert y == pytest.approx((g.ny - 1) / 2.0 - 200, abs=1e-8)
