"""Field-dependent PSF: plain and position-dependent PSFs through one code path.

A position-dependent PSF is a few fixed members P_j with weights w_j over the sensor;
a plain PSF is the single member (0, psf, 1.0, 1.0) and must render bit-identically.
"""

import numpy as np
from wcc_etc import AiryPSF, DefocusPSF
from wcc_etc.psfsim import CustomPSF

from wcc_sim.psf import has_wavelength_model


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
