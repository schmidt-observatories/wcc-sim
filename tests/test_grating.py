"""Full-frame slitless grating images (wcc_sim.grating) against wcc_etc.grating."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from wcc_etc.grating import box_weights

from wcc_sim import extract_grating_spectrum, simulate_grating_field
from wcc_sim.grating import blue_fraction, grating_template

RA0, DEC0 = 10.0, 20.0
SHAPE = (601, 601)          # star at pixel (y, x) = (300, 300)
T = 10.0
FAR = 1e6                   # split_x far right: the whole frame is behind the blue half
KW = dict(shape=SHAPE, exptime=T, add_noise=False, oversample=3)


def star(dra_px=0.0, ddec_px=0.0, g=14.0):
    scale = 16.87e-3 / 3600.0   # deg per IMX455 pixel
    return Table({
        "ra": [RA0 - dra_px * scale / np.cos(np.radians(DEC0))],
        "dec": [DEC0 + ddec_px * scale],
        "phot_g_mean_mag": [g],
        "phot_bp_mean_mag": [g + 0.4],
        "phot_rp_mean_mag": [g - 0.4],
    })


def sources(field):
    """Source electrons: the clean image without its sky + dark pedestal."""
    pedestal = (field.models["sky_e_s"] + field.params["dark_e_s"]) * field.params["exptime"]
    return field.image_clean - pedestal[None, :]


@pytest.fixture(scope="module")
def blue():
    return simulate_grating_field(RA0, DEC0, catalog=star(), split_x=FAR, **KW)


@pytest.fixture(scope="module")
def red():
    return simulate_grating_field(RA0, DEC0, catalog=star(), split_x=-FAR, **KW)


def test_blue_fraction_limits():
    assert blue_fraction([-1000, 0, 1000], 0.0, 620.0) == pytest.approx([1.0, 0.5, 0.0])
    f = blue_fraction(np.linspace(-700, 700, 50), 0.0, 620.0)
    assert np.all(np.diff(f) <= 0)


def test_blue_half_disperses_along_x(blue):
    src = sources(blue)
    x = np.flatnonzero(src.sum(axis=0) > 1e-3 * src.sum(axis=0).max())
    y = np.flatnonzero(src.sum(axis=1) > 1e-3 * src.sum(axis=1).max())
    assert np.ptp(x) > 3 * np.ptp(y)
    assert x.max() - 300 > 300 - x.min()          # orders +1, +2 towards +x
    assert blue.catalog["blue_fraction"][0] == 1.0


def test_red_half_disperses_along_y(red):
    src = sources(red)
    x = np.flatnonzero(src.sum(axis=0) > 1e-3 * src.sum(axis=0).max())
    y = np.flatnonzero(src.sum(axis=1) > 1e-3 * src.sum(axis=1).max())
    assert np.ptp(y) > 3 * np.ptp(x)
    assert y.max() - 300 > 300 - y.min()          # towards +y
    assert red.catalog["blue_fraction"][0] == 0.0


def test_rate_matches_catalog_and_template(blue):
    template = grating_template("G0V", "zwo", "blue", oversample=3)
    assert blue.catalog["spt"][0] == "G0V"
    assert blue.catalog["rate_e_s"][0] == pytest.approx(template.total * 10 ** 0.4)
    assert sources(blue).sum() == pytest.approx(blue.catalog["rate_e_s"][0] * T, rel=1e-4)


@pytest.mark.parametrize("half", ["blue", "red"])
def test_band_box_sums_match_etc(half, blue, red):
    """Each band's box holds the electrons the ETC's own image puts in it."""
    field = blue if half == "blue" else red
    g = field.models["gratings"][half]
    # the ETC grating of the same star: the G0V template scene, scaled to G = 14
    from wcc_etc import Simulation
    from wcc_etc.grating import GratingSimulation
    from wcc_etc.scene import get_scene

    from wcc_sim.starflux import gaia_g_bandpass

    scene = get_scene("G0V", mag=14.0, magsys="vegamag", bandpass=gaia_g_bandpass())
    etc = GratingSimulation(Simulation.from_sensor_and_scene("zwo:nofilter", scene), half=half)
    ny, nx, x0, y0 = etc.canvas()
    etc_image = etc.rate_image(source_only=True) * T
    src = sources(field)
    if half == "red":
        src = src.T                                # dispersion along x, as the ETC canvas
    cut = src[300 - y0:300 - y0 + ny, 300 - x0:300 - x0 + nx]
    wy = box_weights(ny, y0, etc.aperture_mas / etc.plate_scale_mas)
    for band, (lo, hi) in g.design["bands"].items():
        a, b = x0 + etc.offset_px(lo), x0 + etc.offset_px(hi)
        w = np.outer(wy, box_weights(nx, (a + b) / 2, (b - a) / 2))
        # u is 3.7 px long on a steep spectrum: the ETC's detector-sampled image puts
        # 1.8% more in it than the fine grid does (converged for oversample 3-11)
        rel = 0.025 if band == "u" else 0.005
        assert (cut * w).sum() == pytest.approx((etc_image * w).sum(), rel=rel)


def test_sub_pixel_position_moves_the_image():
    def centroid_y(field):
        src = sources(field)
        return (src.sum(axis=1) * np.arange(src.shape[0])).sum() / src.sum()

    a = simulate_grating_field(RA0, DEC0, catalog=star(), split_x=FAR, **KW)
    b = simulate_grating_field(RA0, DEC0, catalog=star(ddec_px=0.35), split_x=FAR, **KW)
    assert centroid_y(b) - centroid_y(a) == pytest.approx(0.35, abs=1 / 6 + 0.01)


def test_star_on_the_split_gets_both_spectra(blue, red):
    both = simulate_grating_field(RA0, DEC0, catalog=star(), **KW)
    assert both.params["grating_split_x"] == 300.0
    assert both.catalog["blue_fraction"][0] == pytest.approx(0.5)
    expected = 0.5 * (sources(blue) + sources(red))
    assert np.abs(sources(both) - expected).max() < 1e-3 * expected.max()


def test_sky_follows_the_halves(blue, red):
    sky_b, sky_r = blue.params["sky_blue_e_s"], blue.params["sky_red_e_s"]
    assert sky_b > 0 and sky_r > 0 and sky_b != sky_r
    assert np.allclose(blue.models["sky_e_s"], sky_b)
    assert np.allclose(red.models["sky_e_s"], sky_r)
    empty = simulate_grating_field(RA0, DEC0, catalog=star()[:0], **KW)
    assert len(empty.catalog) == 0
    sky = empty.models["sky_e_s"]
    assert sky[300] == pytest.approx(0.5 * (sky_b + sky_r))
    assert np.all(np.diff(sky) * np.sign(sky_r - sky_b) >= 0)     # blue level -> red level
    assert np.allclose(empty.image_clean, (sky + empty.params["dark_e_s"]) * T, rtol=1e-5)


def test_seed_and_fits_output(tmp_path):
    kw = dict(KW, add_noise=True, seed=3, catalog=star(), split_x=FAR)
    path = tmp_path / "grating.fits"
    a = simulate_grating_field(RA0, DEC0, output=path, **kw)
    b = simulate_grating_field(RA0, DEC0, **kw)
    assert np.array_equal(a.image_adu, b.image_adu)
    with fits.open(path) as hdul:
        header = hdul["SCI"].header
        assert header["GRATING"] is True and header["GRORDERS"] == "-1,0,1,2"
        assert header["GRDISP"] == pytest.approx(0.0822, abs=1e-4)
        assert "blue_fraction" in hdul["CAT"].columns.names


def test_hwk_sensor_and_bad_sensor():
    field = simulate_grating_field(RA0, DEC0, sensor="qcmos", catalog=star(), **KW)
    assert field.params["sensorfilter"] == "qcmos:nofilter"
    assert sources(field).sum() > 0
    with pytest.raises(ValueError, match="sensor must be"):
        simulate_grating_field(RA0, DEC0, sensor="ccd", catalog=star(), **KW)


def test_saturated_flag_is_the_stars_own_peak(blue):
    assert blue.catalog["saturated"][0] and blue.saturation_mask.any()    # G = 14 in 10 s
    faint = simulate_grating_field(RA0, DEC0, catalog=star(g=19.0), split_x=FAR, **KW)
    assert not faint.catalog["saturated"][0] and not faint.saturation_mask.any()


# -- extract_grating_spectrum ------------------------------------------------ #

@pytest.mark.parametrize("half", ["blue", "red"])
def test_extracted_flux_is_the_stars_spectrum(half, blue, red):
    """Away from the band edges the extracted flux is the star's template within 10%."""
    spec = extract_grating_spectrum(blue if half == "blue" else red, 0, noisy=False)
    ratio = spec["flux"][4:-4] / spec["flux_model"][4:-4]
    assert spec["half"] == half
    assert np.max(np.abs(ratio - 1)) < 0.1


def test_extraction_follows_a_sub_pixel_position():
    """A star off the pixel centre is extracted at its own wavelengths."""
    field = simulate_grating_field(RA0, DEC0, catalog=star(0.3, -0.2), split_x=FAR, **KW)
    spec = extract_grating_spectrum(field, 0, noisy=False)
    ratio = spec["flux"][3:-3] / spec["flux_model"][3:-3]
    assert np.max(np.abs(ratio - 1)) < 0.1


def test_extraction_on_the_split_corrects_for_the_beam_fraction():
    """Half the beam on each half: both spectra are scaled back to the full flux."""
    field = simulate_grating_field(RA0, DEC0, catalog=star(), **KW)
    for half in ("blue", "red"):
        spec = extract_grating_spectrum(field, 0, half=half, noisy=False)
        assert spec["beam_fraction"] == pytest.approx(0.5)
        assert np.nanmedian(spec["flux"] / spec["flux_model"]) == pytest.approx(1.0, abs=0.05)


def test_noisy_extraction_scatters_by_its_errors():
    """Noisy realisations of an unsaturated star scatter about the clean spectrum by flux_err."""
    pulls = []
    for seed in range(10):
        field = simulate_grating_field(RA0, DEC0, catalog=star(g=17.0), split_x=FAR,
                                       seed=seed, **{**KW, "add_noise": True})
        noisy = extract_grating_spectrum(field, 0)
        clean = extract_grating_spectrum(field, 0, noisy=False)
        pulls.append((noisy["flux"] - clean["flux"]) / noisy["flux_err"])
    assert not noisy["saturated"].any()
    assert np.std(pulls) == pytest.approx(1.0, abs=0.15)


def test_saturated_columns_are_flagged(blue):
    """The G = 14 star saturates in 10 s: its brightest columns are flagged."""
    spec = extract_grating_spectrum(blue, 0)
    assert spec["saturated"].any() and not spec["saturated"].all()


def test_extraction_refuses_what_it_cannot_do(blue):
    """A star with no light on the half, a trace off the frame, a non-grating field."""
    with pytest.raises(ValueError, match="no light"):
        extract_grating_spectrum(blue, 0, half="red")
    edge = simulate_grating_field(RA0, DEC0, catalog=star(290.0), split_x=FAR, **KW)
    assert edge.catalog["x"][0] > 560     # the first order runs off the right edge
    with pytest.raises(ValueError, match="leaves the frame"):
        extract_grating_spectrum(edge, 0)
    blue_params = dict(blue.params, grating=False)
    with pytest.raises(ValueError, match="not a grating"):
        extract_grating_spectrum(type(blue)(
            image_adu=blue.image_adu, image_e=blue.image_e, image_clean=blue.image_clean,
            saturation_mask=blue.saturation_mask, wcs=blue.wcs, catalog=blue.catalog,
            params=blue_params), 0)
