"""Detector geometry for the WCC focal plane (array dims live here, not in wcc_etc)."""

import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from wcc_etc import Simulation
from wcc_etc.io import KIND_NAMES, SENSORFILTER_FOCUS
from wcc_etc.scene import get_scene

from .wcsutil import build_wcs

# Full-frame pixel counts (manufacturer values; wcc_etc Sensor only stores area).
ARRAY_DIMS = {
    "zwo": (9568, 6380),   # Sony IMX455 / ZWO ASI6200MM
    "qcmos": (4096, 2304), # Hamamatsu HWK4123
}

FOCUS_WAVES = {"0wave": 0, "1wave": 1, "2wave": 2}


def _validate_sensorfilter(sensorfilter):
    """Validate that sensorfilter is known. Raises ValueError with valid keys."""
    if sensorfilter not in SENSORFILTER_FOCUS:
        raise ValueError(
            f"Unknown sensorfilter {sensorfilter!r}. "
            f"Valid keys: {sorted(SENSORFILTER_FOCUS)}"
        )


@dataclass(frozen=True)
class DetectorGeometry:
    nx: int
    ny: int
    pixel_size_um: float
    plate_scale_mas: float
    default_focus: int


def make_base_simulation(sensorfilter, gain_mode=None):
    """A wcc_etc Simulation for this sensorfilter (G2V mag-15 source, zodi bg).

    Used for geometry, PSF context parameters, and sky/dark rates. Raises
    ValueError listing valid keys for an unknown sensorfilter. `gain_mode`
    selects the readout gain for detectors that have several (qCMOS: "high"
    is the 32x photon-number-resolving mode, "low" the 1x mode); None takes
    the wcc_etc config default.
    """
    _validate_sensorfilter(sensorfilter)
    return Simulation.from_sensorfilter(
        sensorfilter, get_scene("G2V", mag=15.0), gain_mode=gain_mode
    )


def saturation_level_e(sensor):
    """Per-frame electron ceiling: min(full well, ADC full scale x gain).

    The qCMOS in its 32x high-gain mode clips at the 12-bit ADC, 4095 ADU x
    0.1348 e-/ADU = 552 e-, long before the 7500 e- well (#17); in the 1x
    low-gain mode (4.132 e-/ADU) the well clips first. Bright fields want
    `gain_mode="low"`. Recorded in the FITS header as SATLEVEL.
    """
    gain = float(sensor.gain.to(u.electron / u.ct).value)
    adc_e = float(sensor.adc_max.to(u.ct).value) * gain
    well = sensor.meta.get("well_depth")
    return adc_e if well is None else min(float(well), adc_e)


def get_geometry(sensorfilter, sim=None):
    _validate_sensorfilter(sensorfilter)
    if sim is None:
        sim = make_base_simulation(sensorfilter)
    kind = sensorfilter.split(":", 1)[0]
    kind = KIND_NAMES.get(kind, kind)
    nx, ny = ARRAY_DIMS[kind]
    plate_mas = (
        sim.sensor.get_plate_scale(sim.telescope).to("arcsec/pix").value * 1000.0
    )
    return DetectorGeometry(
        nx=nx,
        ny=ny,
        pixel_size_um=float(sim.sensor.pixel_size.value),
        plate_scale_mas=plate_mas,
        default_focus=FOCUS_WAVES[SENSORFILTER_FOCUS[sensorfilter]],
    )


@lru_cache(maxsize=None)
def _cached_geometry(sensorfilter):
    return get_geometry(sensorfilter)


class DetectorFrame(NamedTuple):
    """A detector placed on the sky: WCS, array shape and pixel scale."""

    wcs: WCS                 # TAN WCS with pa applied
    shape: tuple             # (ny, nx)
    plate_scale_mas: float
    sensorfilter: str
    pointing: tuple          # (ra, dec) [deg] of the detector centre
    pa: float                # detector +y axis, deg E of N
    centre: tuple = None     # (ra, dec) [deg] the offset was applied to
    offset_arcsec: tuple = (0.0, 0.0)   # (dRA, dDec) [arcsec] from centre to pointing
    subarray: tuple = None   # (y0, x0, ny, nx) [px]: sensor position of frame pixel (0, 0)
                             # and frame size; set by from_sensor

    @classmethod
    def from_sensor(cls, sensorfilter, centre, offset_arcsec=(0.0, 0.0), pa=0.0, shape=None):
        """Detector `sensorfilter` pointed at `centre` (ra, dec) [deg], offset, then rotated.

        The offset (dRA, dDec) [arcsec] is applied first, on the sky
        (SkyCoord.spherical_offsets_by), giving the pointing of the sensor centre; `pa` then
        rotates the detector about the pointing (build_wcs convention). `shape` (ny, nx),
        integers, defaults to the full detector; a smaller one gives a subarray centred on the
        sensor. The frame records its place on the sensor as `subarray`.
        """
        geom = _cached_geometry(sensorfilter)
        return cls._from_subarray(geom, sensorfilter, centre, offset_arcsec, pa,
                                  cls._subarray_from_shape(shape, geom))

    @staticmethod
    def _subarray_from_shape(shape, geom):
        """(y0, x0, ny, nx) of a frame of `shape` centred on the sensor; None: the full sensor.

        Purpose: `shape` is the user-facing frame size, while wcc-sim works with the frame's
        place on the sensor from here on, so a later user-facing subarray needs no change
        downstream. ValueError unless shape is two positive integers.
        """
        shape = (geom.ny, geom.nx) if shape is None else tuple(shape)
        if len(shape) != 2 or any(int(n) != n or n < 1 for n in shape):
            raise ValueError(f"shape must be (ny, nx) with positive integers, got {shape!r}")
        ny, nx = shape
        return ((geom.ny - ny) / 2.0, (geom.nx - nx) / 2.0, ny, nx)

    @classmethod
    def _from_subarray(cls, geom, sensorfilter, centre, offset_arcsec, pa, subarray):
        """Frame reading out `subarray` (y0, x0, ny, nx) of the sensor, pointing at its centre.

        Purpose: the one place that builds a frame from its place on the sensor; from_sensor
        (via shape) and a later user-facing subarray (named or off-centre readout windows)
        both end here. The WCS reference pixel is the sensor centre in frame coordinates, for
        any origin (half-integer, negative or an integer window).
        """
        y0, x0, ny, nx = subarray
        shape = (ny, nx)
        if offset_arcsec[0] == 0 and offset_arcsec[1] == 0:
            # exactly the centre: no SkyCoord round trip, so the WCS is bit-identical
            # to build_wcs(centre, ...) as simulate_field always built it
            pointing = (float(centre[0]), float(centre[1]))
        else:
            moved = SkyCoord(centre[0] * u.deg, centre[1] * u.deg).spherical_offsets_by(
                offset_arcsec[0] * u.arcsec, offset_arcsec[1] * u.arcsec)
            pointing = (float(moved.ra.deg), float(moved.dec.deg))
        wcs = build_wcs(pointing[0], pointing[1], geom.plate_scale_mas, pa, shape)
        # reference pixel (FITS, 1-based) at the sensor centre; for a centred subarray this is
        # (n + 1) / 2, the value build_wcs set (half-integers, exact in floating point)
        wcs.wcs.crpix = [(geom.nx - 1) / 2.0 - x0 + 1.0, (geom.ny - 1) / 2.0 - y0 + 1.0]
        return cls(wcs, shape, geom.plate_scale_mas, sensorfilter, pointing, pa,
                   (float(centre[0]), float(centre[1])),
                   (float(offset_arcsec[0]), float(offset_arcsec[1])), subarray)

    def _lies_on_sensor(self):
        """True if the subarray lies wholly on the sensor (any origin, integer or not)."""
        y0, x0, ny, nx = self.subarray
        geom = _cached_geometry(self.sensorfilter)
        return y0 >= 0 and x0 >= 0 and y0 + ny <= geom.ny and x0 + nx <= geom.nx

    def subarray_params(self):
        """params entries of the FITS subarray cards; {} unless the frame is an integer window.

        Purpose: records where the frame lies on the sensor (JWST convention, 1-based, x
        first) whenever that is a readout window a detector could deliver.
        """
        if self.subarray is None or not self._lies_on_sensor():
            return {}
        y0, x0, ny, nx = self.subarray
        if y0 != int(y0) or x0 != int(x0):
            return {}
        return {"subarray_start_x": int(x0) + 1, "subarray_start_y": int(y0) + 1,
                "subarray_size_x": int(nx), "subarray_size_y": int(ny)}

    def sensor_offset(self):
        """(dy, dx) [px]: position of frame pixel (0, 0) on the full sensor.

        Purpose: a field-dependent PSF is described on the whole sensor, while wcc-sim
        renders into a frame that may be a smaller subarray; this offset converts frame
        positions into the sensor positions the PSF needs. It is the origin of the frame's
        subarray (set by from_sensor), so it holds for centred frames and readout windows
        alike. ValueError if the frame has no subarray or reaches beyond the sensor (the
        PSF there would only be extrapolated).
        """
        if self.subarray is None:
            raise ValueError("frame has no subarray; build it with DetectorFrame.from_sensor")
        y0, x0, ny, nx = self.subarray
        if not self._lies_on_sensor():
            raise ValueError(f"frame {ny} x {nx} px at sensor ({y0}, {x0}) reaches beyond "
                             f"the sensor of {self.sensorfilter}")
        return float(y0), float(x0)

    def psf_members(self, psf, ys, xs):
        """The PSF members and their weights for sources at frame positions ys, xs [px].

        Purpose: lets the renderers treat a PSF that changes across the sensor as a few fixed
        PSFs (members), each rendered once and applied to the sources with its own weight per
        position, so plain and field-dependent PSFs share one code path.

        Returns [(j, psf_j, wy, wx)]: member index, member PSF, weights per row position (wy)
        and per column position (wx). A PSF with a method weighted_members(*, ys, xs)
        (position-dependent, e.g. SensorPSF) is asked at the sensor positions of the sources
        (self.sensor_offset) and its answer is returned unchanged; any other PSF gives the
        single member [(0, psf, 1.0, 1.0)], which leaves the rendering unchanged. ys, xs: 1-D;
        the row and column centres of an image's sub-pixels, or the paired positions of stars.
        """
        members_of = getattr(psf, "weighted_members", None)
        if members_of is None:
            return [(0, psf, 1.0, 1.0)]
        dy, dx = self.sensor_offset()
        return members_of(ys=np.asarray(ys, dtype=float) + dy,
                          xs=np.asarray(xs, dtype=float) + dx)


def detector_frame(sensorfilter, centre, offset_arcsec=(0.0, 0.0), pa=0.0, shape=None):
    """Deprecated alias of DetectorFrame.from_sensor; warns, then returns the same frame."""
    warnings.warn("detector_frame is deprecated; use DetectorFrame.from_sensor",
                  DeprecationWarning, stacklevel=2)
    return DetectorFrame.from_sensor(sensorfilter, centre, offset_arcsec=offset_arcsec,
                                     pa=pa, shape=shape)
