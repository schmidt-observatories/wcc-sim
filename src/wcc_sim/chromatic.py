"""Spectrum-weighted effective PSFs and band-averaged extinction factors.

Convolution is linear, so the band-integrated image of a source with photon
spectrum S(lambda) equals its surface-brightness model convolved with ONE
effective PSF: sum_i w_i PSF(lambda_i), with w_i proportional to the
integral of S(lambda) T(lambda) over node sub-bands (T = total throughput,
sim.sensor.bandpass). Per-wavelength image convolution is never needed for
a component with a single spectrum.

The weighted sum is a wcc_etc PolychromaticPSF (nodes and weights from
band_nodes) rendered with psf.render_psf. Only PSFs with a wavelength model
(psf.has_wavelength_model: Airy, or "waves" scaling) are weighted;
wcc_etc.DefocusPSF is a fixed measured Huygens image, so focus=1,2 return the
monochromatic stamp (documented passthrough).

Reddening enters twice, consistently: attenuation_factor() gives the
band-averaged rate multiplier for a Fitzpatrick (1999) R_V=3.1 curve, and
band_nodes(ebv=...) reddens the weights so a dusty source also gets a
redder effective PSF. wcc_etc itself is never modified.
"""

from collections import OrderedDict
from functools import lru_cache

import numpy as np
from astropy import units as u
from dust_extinction.parameter_averages import F99
from wcc_etc import PolychromaticPSF
from wcc_etc.scene import get_scene_element

from .detectors import make_base_simulation
from .psf import default_stamp, has_wavelength_model, make_psf_source, render_psf

_N_WAVE = 4096  # fine-grid points for band integrals
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy<2 has no trapezoid


def band_support(sim, frac=0.005):
    """(lo, hi) wavelength bounds in Angstrom where throughput > frac*peak."""
    bp = sim.sensor.bandpass
    ws = bp.waveset
    t = bp(ws).value
    m = t > frac * t.max()
    return float(ws[m].min().value), float(ws[m].max().value)


def _weighted_flux(sim, spectrum, ebv=0.0, rv=3.1):
    """(wave_aa, S*T [*extinction]) on a fine grid across the band."""
    lo, hi = band_support(sim)
    wave = np.linspace(lo, hi, _N_WAVE) * u.AA
    st = (spectrum(wave) * sim.sensor.bandpass(wave)).value
    if ebv > 0.0:
        st = st * F99(Rv=rv).extinguish(wave, Ebv=ebv)
    return wave.value, st


def effective_wavelength_m(sim, spectrum, ebv=0.0, rv=3.1):
    """Photon-weighted effective wavelength [m] of spectrum x throughput.

    The wavelength wcc_etc renders a monochromatic PSF at (its
    ``Simulation.effective_wavelength``), as opposed to the filter pivot
    that ``sim.sensor.wavelength`` holds: the Airy scale is linear in
    wavelength, and an M5V star through the broad band sits ~130 nm redward
    of the pivot (issue #20).
    """
    wave_aa, st = _weighted_flux(sim, spectrum, ebv=ebv, rv=rv)
    if st.sum() <= 0.0:
        raise ValueError("spectrum has no flux inside the bandpass")
    return float(np.average(wave_aa, weights=st)) * 1e-10


def band_nodes(sim, spectrum, n_nodes=7, ebv=0.0, rv=3.1):
    """Node wavelengths [m] and unit-sum weights for the effective PSF.

    Weights are S(lambda)*T(lambda) integrals over n_nodes equal sub-bands;
    each node sits at its sub-band's flux-weighted mean wavelength.
    """
    if n_nodes < 1:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
    wave_aa, st = _weighted_flux(sim, spectrum, ebv=ebv, rv=rv)
    edges = np.linspace(wave_aa[0], wave_aa[-1], n_nodes + 1)
    idx = np.clip(np.searchsorted(edges, wave_aa) - 1, 0, n_nodes - 1)
    weights = np.zeros(n_nodes)
    waves_aa = 0.5 * (edges[:-1] + edges[1:])  # fallback: bin centers
    for i in range(n_nodes):
        s = st[idx == i]
        weights[i] = s.sum()
        if s.sum() > 0.0:
            waves_aa[i] = np.average(wave_aa[idx == i], weights=s)
    total = weights.sum()
    if total <= 0.0:
        raise ValueError("spectrum has no flux inside the bandpass")
    return waves_aa * 1e-10, weights / total


# Effective PSFs per spectral template, shared by all calls whose PSF has the
# same identity (cache_key()); least recently used entries are dropped beyond
# _EFF_PSF_CACHE_MAX. Each entry holds (psf, result): keeping the PSF alive
# means an id()-based key (CustomPSF) cannot be reused meanwhile.
_EFF_PSF_CACHE_MAX = 64
_EFF_PSF_CACHE = OrderedDict()


def _as_psf(psf):
    """A wcc_etc PSFSource, or a focus value 0/1/2 (the focus route, kept until focus= is dropped)."""
    return make_psf_source(psf) if isinstance(psf, (int, np.integer)) else psf


def effective_psf(sim, psf, spectrum=None, oversample=11, stamp_npix=None,
                  jitter_sigma_mas=None, n_nodes=7, ebv=0.0):
    """Spectrum-weighted oversampled PSF: sum_i w_i PSF(lambda_i).

    `psf`: a wcc_etc PSFSource, or a focus value 0/1/2 (focus route). The sum
    is a PolychromaticPSF(band_nodes(...), base=psf). Monochromatic
    passthrough at the pivot wavelength without a wavelength model
    (has_wavelength_model; focus != 0) or without a spectrum. With
    ``n_nodes == 1`` the PSF is monochromatic at the spectrum's effective
    wavelength -- the ETC's own choice, and the default for point sources in
    simulate_field.
    """
    if n_nodes < 1:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
    psf = _as_psf(psf)
    if stamp_npix is None:
        stamp_npix = default_stamp(psf, sim, jitter_sigma_mas)
    kw = dict(oversample=oversample, stamp_npix=stamp_npix,
              jitter_sigma_mas=jitter_sigma_mas)
    if not has_wavelength_model(psf) or spectrum is None:
        return render_psf(sim, psf, **kw)
    if n_nodes == 1:
        return render_psf(
            sim, psf, wavelength_nm=effective_wavelength_m(sim, spectrum, ebv=ebv) * 1e9, **kw)
    waves_m, weights = band_nodes(sim, spectrum, n_nodes=n_nodes, ebv=ebv)
    return render_psf(sim, PolychromaticPSF(waves_m, weights, base=psf), **kw)


def effective_psf_for_spt(sim, sensorfilter, spt, ebv, psf, oversample,
                          stamp_npix=None, jitter_sigma_mas=None, n_nodes=7):
    """Cached effective PSF for one spectral template (+ optional reddening).

    `psf` as in effective_psf. `spt` is coerced to str for the wcc_etc
    type-is-str dispatch. The cache key resolves jitter/stamp defaults first so
    equivalent calls share; it holds the PSF's cache_key(), so different PSFs
    never share an entry.
    """
    psf = _as_psf(psf)
    if stamp_npix is None:
        stamp_npix = default_stamp(psf, sim, jitter_sigma_mas)
    if jitter_sigma_mas is None:
        jitter_sigma_mas = float(sim.telescope.jitter_sigma.to("mas").value)
    key = (
        sensorfilter, str(spt), round(float(ebv), 4), psf.cache_key(),
        int(oversample), int(stamp_npix), round(float(jitter_sigma_mas), 3),
        int(n_nodes),
    )
    hit = _EFF_PSF_CACHE.get(key)
    if hit is not None:
        _EFF_PSF_CACHE.move_to_end(key)
        return hit[1]
    spectrum = get_scene_element(str(spt), mag=15.0).spectrum
    out = effective_psf(
        sim, psf, spectrum, oversample=oversample, stamp_npix=stamp_npix,
        jitter_sigma_mas=jitter_sigma_mas, n_nodes=n_nodes, ebv=float(ebv),
    )
    _EFF_PSF_CACHE[key] = (psf, out)
    if len(_EFF_PSF_CACHE) > _EFF_PSF_CACHE_MAX:
        _EFF_PSF_CACHE.popitem(last=False)
    return out


@lru_cache(maxsize=256)
def effective_wavelength_nm_for_spt(sensorfilter, spt, ebv=0.0):
    """Effective wavelength [nm] of one spectral template in a sensorfilter."""
    from .detectors import make_base_simulation

    sim = make_base_simulation(sensorfilter)
    spectrum = get_scene_element(str(spt), mag=15.0).spectrum
    return effective_wavelength_m(sim, spectrum, ebv=float(ebv)) * 1e9


@lru_cache(maxsize=256)
def attenuation_factor(template, ebv, sensorfilter, rv=3.1):
    """Band-averaged flux attenuation of `template` for a given E(B-V).

    a = int S T 10^(-0.4 A(lambda)) dlambda / int S T dlambda with a
    Fitzpatrick (1999) curve; the exact broadband dimming factor to apply
    to the unreddened wcc_etc count rate.
    """
    ebv = float(ebv)
    if ebv < 0.0:
        raise ValueError(f"ebv must be >= 0, got {ebv}")
    if ebv == 0.0:
        return 1.0
    sim = make_base_simulation(sensorfilter)
    spectrum = get_scene_element(str(template), mag=15.0).spectrum
    wave_aa, st = _weighted_flux(sim, spectrum)
    trans = F99(Rv=rv).extinguish(wave_aa * u.AA, Ebv=ebv)
    return float(_trapezoid(st * trans, wave_aa) / _trapezoid(st, wave_aa))
