"""PSF wings and scattered light of the slitless grating images."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from wcc_sim import simulate_grating_field
from wcc_sim.detectors import detector_frame
from wcc_sim.grating import (DEFAULT_ORDERS, WING_REF_NM, _lattice, _trace,
                             blue_fraction)
from wcc_sim.scatter import scatter_halo

RA0, DEC0 = 10.0, 20.0
T = 10.0
G = 9.0
FLUX_E = 10 ** (-0.4 * (G - 15.0)) * T      # template electrons scale (REF_MAG = 15)


def star_at(x, y, shape, g=G):
    ra, dec = detector_frame("zwo:r", (RA0, DEC0), shape=shape).wcs.pixel_to_world_values(x, y)
    return Table({"ra": [float(ra)], "dec": [float(dec)], "phot_g_mean_mag": [g],
                  "phot_bp_mean_mag": [g + 0.4], "phot_rp_mean_mag": [g - 0.4]})


def far_light(on, off):
    """What wings/scatter add: the image minus the (rescaled) templates."""
    wing = on.models["wing"]
    gain = getattr(wing, "core_scale", 1.0) / wing.flux_norm(32.0)
    pedestal = float(off.image_clean.min())
    return (on.image_clean.astype(float) - pedestal
            - (off.image_clean.astype(float) - pedestal) * gain)


def brute_force(field, half, x0, y0, index):
    """Sum over every trace sample of flux x profile outside that sample's 65 px stamp."""
    wing = field.models["wing"]
    norm = wing.flux_norm(32.0)
    t, f, wave = _trace("G0V", "zwo", half, DEFAULT_ORDERS, ())
    ny, nx = field.image_clean.shape
    yy, xx = np.mgrid[:ny, :nx].astype(float)
    out, near = np.zeros((ny, nx)), np.zeros((ny, nx), dtype=bool)
    for weights, profile in (
            (f * wave / WING_REF_NM * wing.core_scale / norm,
             lambda r: wing.core.profile(np.maximum(r, 1.0))),
            (f * (wave / 450.0) ** -index / norm, wing.halo.profile)):
        for offset, w in zip(*_lattice(t, weights, 1.0)):
            dx = xx - x0 - (offset if half == "blue" else 0.0)
            dy = yy - y0 - (0.0 if half == "blue" else offset)
            near |= (np.abs(dx) < 35) & (np.abs(dy) < 35)
            out += FLUX_E * w * profile(np.hypot(dx, dy)) * ((np.abs(dx) > 32) | (np.abs(dy) > 32))
    return out, near


@pytest.mark.parametrize("half, split, pos", [("blue", 1e6, (171.37, 140.81)),
                                              ("red", -1e6, (250.3, 90.6))])
def test_far_field_matches_brute_force(half, split, pos):
    shape = (300, 500)
    kw = dict(catalog=star_at(*pos, shape), shape=shape, add_noise=False, split_x=split,
              exptime=T, oversample=3, scatter_index=0.8)
    on = simulate_grating_field(RA0, DEC0, **kw)
    off = simulate_grating_field(RA0, DEC0, wings=False, **kw)
    assert on.catalog["spt"][0] == "G0V"
    reference, near = brute_force(on, half, *pos, index=0.8)
    far = far_light(on, off)
    # the pixel row at the edge of the stamp is defined to +-1 px; compare beyond it
    ok = ~near
    assert np.abs(far[ok] / reference[ok] - 1.0).max() < 0.005
    assert far[ok].sum() == pytest.approx(reference[ok].sum(), rel=1e-3)


def test_wings_off_is_the_template_image_and_scatter_adds_to_the_wing():
    shape = (200, 400)
    kw = dict(catalog=star_at(150.0, 100.0, shape), shape=shape, add_noise=False,
              split_x=1e6, exptime=T, oversample=3)
    off = simulate_grating_field(RA0, DEC0, wings=False, **kw)
    wing_only = simulate_grating_field(RA0, DEC0, scatter=False, **kw)
    both = simulate_grating_field(RA0, DEC0, **kw)
    assert off.params["wings"] is False and off.params["scatter"] is False
    assert wing_only.params["scatter"] is False and wing_only.params["wing_alpha"] < -2
    corner = (slice(0, 20), slice(380, 400))                    # > 200 px from the trace
    floor = float(off.image_clean.min())
    assert np.allclose(off.image_clean[corner], floor)          # no starlight without wings
    assert (wing_only.image_clean[corner] > floor).all()
    assert (both.image_clean[corner] > wing_only.image_clean[corner]).all()
    assert both.params["scatter_fraction"] == pytest.approx(7.13e-3, rel=1e-3)
    # scatter=False ignores the scattered fraction; wings=False ignores both
    again = simulate_grating_field(RA0, DEC0, wings=False, scatter=True, **kw)
    assert np.array_equal(again.image_clean, off.image_clean)


def test_halo_reaches_the_other_half_with_that_halfs_light():
    """Far from a blue-half star, a red-half pixel sees its 600-1100 nm light only."""
    shape = (200, 3000)
    x0, y0 = 150.0, 100.0
    kw = dict(catalog=star_at(x0, y0, shape), shape=shape, add_noise=False, exptime=T,
              oversample=3)
    on = simulate_grating_field(RA0, DEC0, **kw)                 # split at x = 1499.5
    off = simulate_grating_field(RA0, DEC0, wings=False, **kw)
    assert on.catalog["blue_fraction"][0] == 1.0
    far = far_light(on, off)
    wing = on.models["wing"]
    norm = wing.flux_norm(32.0)
    xp = 2850                                                    # blue fraction 0 here
    assert blue_fraction(xp, on.params["grating_split_x"],
                         on.params["grating_beam_radius_px"]) == 0.0
    t, f, wave = _trace("G0V", "zwo", "red", DEFAULT_ORDERS, ())
    r = np.hypot(xp - x0, 0.0)
    expected = FLUX_E / norm * ((f * wave / WING_REF_NM).sum() * wing.core_scale
                                * wing.core.profile(r) + f.sum() * wing.halo.profile(r))
    assert far[int(y0), xp] == pytest.approx(expected, rel=0.01)
    # the same star's blue light would be brighter: the halves pass different light
    blue_total = _trace("G0V", "zwo", "blue", DEFAULT_ORDERS, ())[1].sum()
    assert blue_total > 1.2 * f.sum()


def test_scatter_index_scales_the_halo_with_wavelength():
    shape = (200, 1600)
    x0, y0, xp = 100.0, 100.0, 1500                              # 1400 px: halo-dominated
    kw = dict(catalog=star_at(x0, y0, shape), shape=shape, add_noise=False, exptime=T,
              oversample=3, split_x=1e6)
    off = simulate_grating_field(RA0, DEC0, wings=False, **kw)
    wing_only = far_light(simulate_grating_field(RA0, DEC0, scatter=False, **kw), off)
    t, f, wave = _trace("G0V", "zwo", "blue", DEFAULT_ORDERS, ())

    def halo_at(index):
        on = simulate_grating_field(RA0, DEC0, scatter_index=index, **kw)
        wing = on.models["wing"]
        # remove the diffraction part, rescaled from the scatter-free run
        scale = wing.core_scale / wing.flux_norm(32.0) * wing.core.flux_norm(32.0)
        return far_light(on, off)[int(y0), xp] - wing_only[int(y0), xp] * scale, on

    h0, f0 = halo_at(0.0)
    h1, f1 = halo_at(1.0)
    assert h1 / h0 == pytest.approx((f * (wave / 450.0) ** -1.0).sum() / f.sum(), rel=0.01)
    assert f0.params["scatter_index"] == 0.0 and f1.params["scatter_index"] == 1.0
    # an index per radius: 1 at the radius of the test pixel, whatever it is elsewhere
    ht, ft = halo_at((np.array([10.0, 1024.0, 2048.0, 40000.0]), np.array([3.0, 1.0, 1.0, 0.0])))
    assert ht == pytest.approx(h1, rel=0.02)
    assert ft.params["scatter_index"] == "table"
    with pytest.raises(ValueError, match="scatter_index"):
        simulate_grating_field(RA0, DEC0, scatter_index=(np.array([5.0, 1.0]), np.array([1.0, 1.0])),
                               **kw)


def test_custom_halo_and_fraction():
    shape = (200, 1600)
    kw = dict(catalog=star_at(100.0, 100.0, shape), shape=shape, add_noise=False, exptime=T,
              oversample=3, split_x=1e6)
    off = simulate_grating_field(RA0, DEC0, wings=False, **kw)
    base = simulate_grating_field(RA0, DEC0, **kw)
    doubled = simulate_grating_field(RA0, DEC0, scatter_fraction=2 * 7.13e-3, **kw)
    custom = simulate_grating_field(RA0, DEC0, scatter=scatter_halo(3.76e-3, frac_total=2 * 7.13e-3),
                                    **kw)
    assert doubled.params["scatter_norm"] == "USER"
    assert np.allclose(custom.image_clean, doubled.image_clean)
    pix = (100, 1500)       # the diffraction wing does not double, so somewhat below 2
    assert 1.5 < far_light(doubled, off)[pix] / far_light(base, off)[pix] < 2.0


def test_faint_star_gets_no_ring_zero_but_keeps_the_far_field():
    shape = (300, 500)
    kw = dict(shape=shape, add_noise=False, split_x=1e6, exptime=T, oversample=3)
    faint = star_at(170.0, 140.0, shape, g=21.0)
    on = simulate_grating_field(RA0, DEC0, catalog=faint, **kw)
    off = simulate_grating_field(RA0, DEC0, catalog=faint, wings=False, **kw)
    far = far_light(on, off)
    assert on.params["wing_floor_e"] > 0
    assert far[290, 480] > 0                                     # rings >= 1 include every star
    low = simulate_grating_field(RA0, DEC0, catalog=faint, wing_floor_sigma=1e-9, **kw)
    near = (140 + 40, 170 + 40)                                  # just outside the stamp
    assert far[near] < 0.1 * far_light(low, off)[near]           # ring 0 not drawn below the floor
    assert far_light(low, off)[near] < 0.1 * on.params["wing_floor_e"]    # and it was negligible


def test_header_cards(tmp_path):
    shape = (120, 300)
    path = tmp_path / "g.fits"
    simulate_grating_field(RA0, DEC0, catalog=star_at(100.0, 60.0, shape, g=16.0), shape=shape,
                           exptime=T, oversample=3, seed=1, scatter_index=0.5, output=path)
    with fits.open(path) as hdul:
        h = hdul["SCI"].header
        assert h["WINGS"] is True and h["SCATTER"] is True
        assert h["SCATIDX"] == 0.5 and h["SCATNORM"] == "F_FOCAL"
        assert h["WINGA"] < -2 and h["WINGFLR"] > 0
