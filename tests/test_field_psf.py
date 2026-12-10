"""Field-dependent PSF: plain and position-dependent PSFs through one code path.

A position-dependent PSF is a few fixed members P_j with weights w_j over the sensor;
a plain PSF is the single member (0, psf, 1.0, 1.0) and must render bit-identically.
"""

import numpy as np
import pytest
from wcc_etc import AiryPSF, DefocusPSF
from wcc_etc.psfsim import CustomPSF, PSFSource

from tests.conftest import DEC0, RA0
from wcc_sim.detectors import DetectorFrame, get_geometry
from wcc_sim.psf import has_wavelength_model
from wcc_sim.wcsutil import build_wcs

SF = "zwo:r"


# --- stand-in for a position-dependent PSF -------------------------------------------------

class GaussPSF(PSFSource):
    """A Gaussian of sigma_um [micron] on the focal plane, centred like the Airy PSF."""

    def __init__(self, sigma_um):
        self.sigma_um = float(sigma_um)

    def render(self, ctx):
        n = ctx.npix
        c = (n - 1) // 2
        s = self.sigma_um / ctx.pixel_size_um
        yy, xx = np.mgrid[:n, :n]
        p = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2.0 * s * s))
        return p / p.sum()

    def cache_key(self):
        return ("GaussPSF", self.sigma_um)


class MixedPSF(PSFSource):
    """sum_j w_j P_j as one PSF (the stand-in's value at one position)."""

    def __init__(self, parts):
        self.parts = [(float(w), p) for w, p in parts]

    def render(self, ctx):
        return sum(w * p.render(ctx) for w, p in self.parts)

    def cache_key(self):
        return ("MixedPSF",) + tuple((w, p.cache_key()) for w, p in self.parts)


class StandIn(PSFSource):
    """Two members, a narrow and a broad Gaussian; the weight of the broad one rises linearly
    with the sensor column over `ramp` (default: the whole sensor), w0 = 1 - w1 (rows do not
    matter). Records the sensor positions it is asked at."""

    position_dependent = True
    scheme = "bilinear"
    n_members = 2

    def __init__(self, sensorfilter=SF, sigmas_um=(4.0, 12.0), ramp=None):
        g = get_geometry(sensorfilter)
        self.ny, self.nx = g.ny, g.nx
        self.ramp = (0.0, g.nx - 1.0) if ramp is None else ramp   # sensor columns of w1 = 0, 1
        self._members = [GaussPSF(s) for s in sigmas_um]
        self.seen = []

    def member(self, j):
        return self._members[j]

    def _w1(self, x):
        lo, hi = self.ramp
        return np.clip((np.asarray(x, dtype=float) - lo) / (hi - lo), 0.0, 1.0)

    def weighted_members(self, *, ys, xs):
        ys, xs = np.asarray(ys, dtype=float), np.asarray(xs, dtype=float)
        self.seen.append((ys, xs))
        w1 = self._w1(xs)
        out = []
        for j, wx in ((0, 1.0 - w1), (1, w1)):
            if np.any(wx > 0):
                out.append((j, self._members[j], np.ones_like(ys), wx))
        return out

    def at(self, *, y, x):
        w1 = float(self._w1(x))
        return MixedPSF([(1.0 - w1, self._members[0]), (w1, self._members[1])])

    def render(self, ctx):
        return self.at(y=(self.ny - 1) / 2.0, x=(self.nx - 1) / 2.0).render(ctx)

    def cache_key(self):
        return ("StandIn",) + tuple(m.cache_key() for m in self._members)

    def cards(self):
        return {"PSFTEST": ("stand-in", "test position-dependent PSF")}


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


# --- subarray cards SUBSTRT1/2, SUBSIZE1/2 -----------------------------------------------

def _cards(frame):
    from wcc_sim.fitswriter import _header_from
    return _header_from(frame.subarray_params(), frame.wcs)


def test_subarray_cards_of_integer_windows():
    g = get_geometry(SF)
    full = DetectorFrame.from_sensor(SF, (RA0, DEC0))
    assert full.subarray_params() == {"subarray_start_x": 1, "subarray_start_y": 1,
                                      "subarray_size_x": g.nx, "subarray_size_y": g.ny}
    ny, nx = g.ny - 2 * 7, g.nx - 2 * 5                      # even size differences
    centred = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(ny, nx))
    h = _cards(centred)
    assert (h["SUBSTRT1"], h["SUBSTRT2"], h["SUBSIZE1"], h["SUBSIZE2"]) == (6, 8, nx, ny)
    win = DetectorFrame._from_subarray(g, SF, (RA0, DEC0), (0.0, 0.0), 0.0,
                                       (200, 3000, 101, 101))
    h = _cards(win)
    assert (h["SUBSTRT1"], h["SUBSTRT2"], h["SUBSIZE1"], h["SUBSIZE2"]) == (3001, 201, 101, 101)


def test_no_subarray_cards_off_the_pixel_grid_or_beyond_the_sensor():
    g = get_geometry(SF)
    odd = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(g.ny - 1, g.nx - 3))
    big = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(g.ny + 2, g.nx))
    for f in (odd, big):
        assert f.subarray_params() == {}
        assert "SUBSTRT1" not in _cards(f)


def test_pointing_cards_name_the_sensor_center():
    from wcc_sim.fitswriter import _CARDS
    assert _CARDS["ra"][1].endswith("sensor center")
    assert _CARDS["dec"][1].endswith("sensor center")



# --- DetectorFrame.psf_members ----------------------------------------------------------

def test_psf_members_of_a_plain_psf_is_one_member_with_weight_one():
    f = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(101, 101))
    psf = AiryPSF()
    members = f.psf_members(psf, np.arange(5.0), np.arange(5.0))
    assert members == [(0, psf, 1.0, 1.0)]
    assert type(members[0][2]) is float and type(members[0][3]) is float


def test_psf_members_asks_at_sensor_positions():
    g = get_geometry(SF)
    s = StandIn()
    f = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(401, 401))
    ys, xs = np.array([0.0, 10.0, 400.0]), np.array([5.0, 7.0, 300.0])   # ys != xs
    members = f.psf_members(s, ys, xs)
    sy, sx = s.seen[-1]
    np.testing.assert_array_equal(sy, ys + (g.ny - 401) / 2.0)
    np.testing.assert_array_equal(sx, xs + (g.nx - 401) / 2.0)
    assert [j for j, *_ in members] == [0, 1]
    win = DetectorFrame._from_subarray(g, SF, (RA0, DEC0), (0.0, 0.0), 0.0,
                                       (200, 3000, 101, 101))
    win.psf_members(s, ys, xs)
    np.testing.assert_array_equal(s.seen[-1][0], ys + 200)
    np.testing.assert_array_equal(s.seen[-1][1], xs + 3000)


def test_psf_members_refuses_frames_off_the_sensor():
    g = get_geometry(SF)
    big = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(g.ny + 2, g.nx))
    with pytest.raises(ValueError, match="beyond the sensor"):
        big.psf_members(StandIn(), [0.0], [0.0])
    bare = big._replace(subarray=None)
    with pytest.raises(ValueError, match="no subarray"):
        bare.sensor_offset()
    assert big.psf_members(AiryPSF(), [0.0], [0.0])[0][2:] == (1.0, 1.0)   # plain: allowed


# --- render_scene: floor_e per star ------------------------------------------------------

def _scene_inputs():
    from wcc_sim.render import bin_oversampled
    from wcc_sim.wings import fit_wing_model

    k, n = 5, 15
    yy, xx = np.mgrid[:n * k, :n * k]
    c = (n * k - 1) / 2
    r = np.hypot(yy - c, xx - c) / k
    psf = (1 + (r / 1.5) ** 2) ** -2.5
    psf /= psf.sum()
    wing = fit_wing_model(bin_oversampled(psf, k))
    xs, ys = np.array([20.3, 40.0, 61.7]), np.array([30.1, 50.5, 22.0])
    return psf, k, wing, xs, ys, np.array([2e5, 5e6, 8e4])


def test_render_scene_floor_per_star_equals_scalar_floor():
    from wcc_sim.render import render_scene

    psf, k, wing, xs, ys, fl = _scene_inputs()
    a = render_scene((80, 90), xs, ys, fl, psf, k, wing=wing, floor_e=3.0)
    b = render_scene((80, 90), xs, ys, fl, psf, k, wing=wing, floor_e=np.full(3, 3.0))
    assert np.array_equal(a, b)
    c = render_scene((80, 90), xs, ys, fl, psf, k, wing=wing, floor_e=np.array([3.0, 30.0, 3.0]))
    assert not np.array_equal(a, c)              # the floors do act per star


def test_render_scene_floor_of_wrong_length_raises():
    from wcc_sim.render import render_scene

    psf, k, wing, xs, ys, fl = _scene_inputs()
    with pytest.raises(ValueError, match="floor_e has shape"):
        render_scene((80, 90), xs, ys, fl, psf, k, wing=wing, floor_e=np.ones(2))


# --- WCCObservation PSF cache per (k, j) ------------------------------------------------

def _observation(psf, shape=(61, 61)):
    from tests.test_observation import component
    from wcc_sim.observation import WCCObservation

    frame = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=shape)
    return WCCObservation(component(ra=RA0, dec=DEC0), frame, psf=psf, stamp_npix=15)


def test_psf_cache_per_k_and_member():
    obs = _observation(AiryPSF())
    assert obs.psf(3) is obs.psf(3, 0)
    assert list(obs._psf_cache) == [(3, 0)] and obs._subgrid_ks() == [3]
    with pytest.raises(ValueError, match="only member 0"):
        obs.psf(3, 1)


def test_psf_of_member_j_renders_that_member():
    from wcc_sim.psf import render_psf

    s = StandIn()
    obs = _observation(s)
    psf_k, _, _ = obs.psf(3, 1)
    expect = render_psf(obs.sim, s.member(1), oversample=3, stamp_npix=15)
    assert np.array_equal(psf_k, expect)
    assert obs._subgrid_ks() == [3]


# --- WCCObservation renders images through DetectorFrame.psf_members ---------------------

def _point_component(frame, x, y, n=11):
    """An image with one bright pixel that lands at frame pixel (x, y)."""
    from astropy.wcs import WCS

    from wcc_sim.fitsimage import ImageInput
    from wcc_sim.imagesource import SkyImageComponent

    sky = frame.wcs.pixel_to_world(x, y)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [sky.ra.deg, sky.dec.deg]
    w.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
    s = 5.58 / 3.6e6
    w.wcs.cd = [[-s, 0.0], [0.0, s]]
    h = w.to_header()
    h["BUNIT"] = "Jy/pixel"
    data = np.zeros((n, n))
    data[n // 2, n // 2] = 1e-3
    return SkyImageComponent(ImageInput.from_fits((data, h)))


def test_plain_psf_renders_through_one_member():
    obs = _observation(AiryPSF())
    sub = obs._rendered()[0][0]
    members = obs._weighted_members(sub)
    psf_k, wing, blend = obs.psf(sub.k)
    assert len(members) == 1
    assert members[0][0] is psf_k and members[0][1] is wing and members[0][2] is blend
    assert members[0][3:] == (1.0, 1.0)
    assert np.array_equal(obs.rate_cutouts()[0].data,
                          sub.render([(psf_k, wing, blend, 1.0, 1.0)]).data)


@pytest.mark.parametrize("x", [12.0, 48.0])
def test_point_source_renders_with_the_mixture_at_its_position(x):
    """Two very different members; a point source left or right of the frame centre gets
    the mixture of its own position, and the total stays within the members' totals."""
    from wcc_sim.observation import WCCObservation

    frame = DetectorFrame.from_sensor(SF, (RA0, DEC0), shape=(61, 61))
    x0 = frame.subarray[1]
    s = StandIn(sigmas_um=(3.0, 15.0), ramp=(x0 + 5.0, x0 + 55.0))
    comp = _point_component(frame, x, 30.0)

    def image(psf):
        return WCCObservation(comp, frame, psf=psf, stamp_npix=15, wings=False,
                              scatter=False).rate_image().astype(float)

    mixed, p0, p1 = image(s), image(s.member(0)), image(s.member(1))
    w1 = float(s._w1(x + x0))
    expect = (1.0 - w1) * p0 + w1 * p1
    np.testing.assert_allclose(mixed, expect, atol=2e-3 * expect.max())
    wrong = w1 * p0 + (1.0 - w1) * p1                # the other side's mixture
    assert np.abs(mixed - wrong).max() > 0.05 * expect.max()
    lo, hi = sorted((p0.sum(), p1.sum()))
    assert lo * (1 - 1e-6) <= mixed.sum() <= hi * (1 + 1e-6)


# --- simulate_field renders stars through DetectorFrame.psf_members ----------------------

def test_star_with_two_members_is_the_weighted_sum_of_the_members(canned_catalog):
    """One bright star with wings: member j carries w_j * flux and its wing floor
    w_j * floor_e, so the frame is exactly sum_j w_j * (frame rendered with member j alone),
    wing tails included (a common floor would cut the weaker member's wing short)."""
    from wcc_sim import simulate_field

    g = get_geometry(SF)
    cx = (g.nx - 1) / 2.0
    s = StandIn(sigmas_um=(3.0, 15.0), ramp=(cx - 30.0, cx + 70.0))   # w1 = 0.3 at the centre

    def clean(psf):
        return simulate_field(RA0, DEC0, sensorfilter=SF, catalog=canned_catalog[:1],
                              shape=(128, 128), stamp_npix=33, seed=1, add_noise=False,
                              wings=True, scatter=False, psf=psf).image_clean.astype(float)

    mixed, c0, c1 = clean(s), clean(s.member(0)), clean(s.member(1))
    expect = 0.7 * c0 + 0.3 * c1
    np.testing.assert_allclose(mixed, expect, rtol=1e-5)


def test_no_stars_with_a_position_dependent_psf_gives_an_empty_source_image(canned_catalog):
    from wcc_sim import simulate_field

    res = simulate_field(RA0, DEC0, sensorfilter=SF, catalog=canned_catalog[:0],
                         shape=(64, 64), stamp_npix=33, seed=1, add_noise=False,
                         psf=StandIn())
    assert res.image_clean.shape == (64, 64)
    assert np.ptp(res.image_clean) == 0.0


# --- detector ------------------------------------------------------------------------------

def test_detector_identity_and_wrapper():
    from wcc_sim.detectors import Detector, make_base_simulation
    from wcc_sim.render import add_noise_and_digitize

    sim = make_base_simulation(SF)
    det = Detector(sim)
    img = np.arange(6.0).reshape(2, 3)
    assert det.respond(img) is img and det.is_identity_response
    assert det.cache_key() == ("identity",)
    src = np.full((4, 5), 100.0, dtype=np.float32)
    src[1, 2] = 1e7                                       # one saturated pixel
    for add_noise in (True, False):
        a = det.read_out(src, 10.0, 2, np.random.default_rng(5), add_noise=add_noise)
        b = add_noise_and_digitize(src, sim, 10.0, 2, np.random.default_rng(5),
                                   add_noise=add_noise)
        for key in ("image_clean", "image_e", "image_adu", "satmask"):
            assert np.array_equal(a[key], b[key]), key
    sky = np.full((4, 5), 3.0)
    c = det.read_out(src, 10.0, 1, np.random.default_rng(0), add_noise=False, sky=sky)
    d = add_noise_and_digitize(src, sim, 10.0, 1, np.random.default_rng(0), add_noise=False,
                               sky=sky)
    assert np.array_equal(c["image_clean"], d["image_clean"])
    with pytest.raises(ValueError):
        det.read_out(src, 10.0, 0, np.random.default_rng(0))


def test_detector_response_acts_on_sources_and_sky_not_on_dark():
    from wcc_sim.detectors import Detector, make_base_simulation
    from wcc_sim.starflux import sky_and_dark_rates

    class Doubling(Detector):
        is_identity_response = False
        calls = 0

        def respond(self, light_e):
            type(self).calls += 1
            return 2.0 * light_e

    sim = make_base_simulation(SF)
    sky, dark = sky_and_dark_rates(sim)
    src = np.full((4, 5), 100.0, dtype=np.float32)
    out = Doubling(sim).read_out(src, 10.0, 1, np.random.default_rng(0), add_noise=False)
    expect = 2.0 * (100.0 + sky * 10.0) + dark * 10.0
    np.testing.assert_allclose(out["image_clean"], expect, rtol=1e-6)
    assert Doubling.calls == 1


def test_entry_points_read_out_through_detector(canned_catalog):
    from wcc_sim import simulate_field
    from wcc_sim.detectors import Detector
    from wcc_sim.render import add_noise_and_digitize

    obs = _observation(AiryPSF())
    assert isinstance(obs.detector, Detector) and obs.detector.is_identity_response
    assert obs.detector.sim is obs.sim
    a = obs.expose(exptime=10.0, seed=3)
    ref = add_noise_and_digitize(obs.rate_image() * np.float32(10.0), obs.sim, 10.0, 1,
                                 np.random.default_rng(3))
    assert np.array_equal(a.image_e, ref["image_e"])
    f = simulate_field(RA0, DEC0, sensorfilter=SF, catalog=canned_catalog, shape=(64, 64),
                       stamp_npix=33, seed=1)
    assert f.image_e.shape == (64, 64)
