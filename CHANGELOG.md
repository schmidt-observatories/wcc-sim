# Changelog

## Unreleased

- `WCCObservation(..., psf=None)` and `simulate_field(..., psf=None)` (last parameter)
  accept a PSF object, any `wcc_etc` `PSFSource` such as `AiryPSF`, `DefocusPSF` or
  `CustomPSF` (`TypeError` otherwise). `psf=` and `focus=` are mutually exclusive
  (`ValueError`); without either, the sensorfilter's `sim.default_psf` is used. A PSF
  with an attribute `sensorfilter` is refused on another sensorfilter. `focus=` is
  unchanged (same results). New helpers in `wcc_sim.psf`: `resolve_psf`,
  `check_psf_for`, `psf_focus`, `psf_key`, `has_wavelength_model`, `render_psf`.
  `chromatic.effective_psf` and `effective_psf_for_spt` take a PSF object instead of a
  focus value (a focus value 0, 1 or 2 is still accepted).
- New `params` keys and FITS cards `psf_source`/`PSFSRC` (class of the PSF) and
  `psf_key`/`PSFKEY` (`psf.psf_key`: the PSF's `cache_key()` with file paths reduced to
  file names). `CHROMPSF` (`params["chromatic"]`) now records whether spectrum-weighted
  PSFs were applied, not whether they were requested. `wcc_phot.check_model_psf` raises
  `ValueError` when a frame's `PSFKEY` differs from the PSF rebuilt from `FOCUS`
  (`render_model_psf`, and `run_photometry` with a model PSF); files without `PSFKEY`
  pass.
- A PSF can report its own default stamp size: `psf.default_stamp(psf, sim)` asks a
  method `default_stamp_px(ctx)`, `ctx` being the `DetectorPSFContext` at detector pitch
  (new helper `psf.detector_context`); the answer must be a positive odd integer
  (`ValueError` otherwise). Without the method: 257 px for a `DefocusPSF`, 129 px for
  any other PSF. An explicit `stamp_npix` still wins.
- New classmethod `wcc_sim.DetectorFrame.from_sensor(sensorfilter, centre,
  offset_arcsec, pa, shape)` builds a detector frame (same arguments and result as
  `detector_frame`); `DetectorFrame` is now exported from `wcc_sim`.
  `wcc_sim.detector_frame` is deprecated: it still returns the same frame but emits a
  `DeprecationWarning`; use `DetectorFrame.from_sensor`. `simulate_field`,
  `simulate_image` and `simulate_grating_field` use the classmethod.
- New method `wcc_sim.resample.Subgrid.render(members)`: PSF rendering of a sub-grid as
  a sum over weighted PSF members, `members = [(psf_k, wing, blend, wy, wx)]` with weights
  per sub-pixel row (wy) and column (wx). A plain PSF is the single member
  `[(psf_k, wing, blend, 1.0, 1.0)]` and renders exactly as `render.render_subgrid` did
  (its code is now the private `Subgrid._convolve`). New helper
  `wcc_sim.psf.unit_weights(wy, wx)`. `render.render_subgrid(sub, psf_k, wing, blend)` is
  deprecated: it still returns the same `Subgrid` but emits a `DeprecationWarning`; use
  `sub.render([(psf_k, wing, blend, 1.0, 1.0)])`. `WCCObservation` uses the method.
- Wavelengths in nm throughout: `psf.detector_context`, `psf.default_stamp`,
  `psf.render_psf` and `psf.render_oversampled_psf` take the keyword-only
  `wavelength_nm` [nm]; `detector_context` is the only place that converts it into the
  wcc_etc context field `ctx.wavelength_m` [m]. Their keyword `wavelength_m` [m] is
  deprecated: it still works (also positionally) but emits a `DeprecationWarning`; giving
  both raises `TypeError`. `WCCObservation`, `simulate_field` and `chromatic.effective_psf`
  pass `wavelength_nm`.
- `psf.has_wavelength_model` also accepts a PSF that declares `follows_wavelength = True`.
- `DetectorFrame` records where it lies on the sensor: new field `subarray = (y0, x0, ny,
  nx)`, set by `from_sensor` from `shape`; the WCS reference pixel is the sensor centre in
  frame pixels (unchanged for frames centred on the sensor).
- FITS cards `SUBSTRT1/2`, `SUBSIZE1/2` (JWST convention) for frames that are whole-pixel
  windows on the sensor; `RA_PNT`/`DEC_PNT` are documented as the sensor centre.
- `DetectorFrame.sensor_offset()` and `DetectorFrame.psf_members(psf, ys, xs)`: the members
  and weights of a position-dependent PSF at sensor positions; a plain PSF is one member
  with weight 1.
- `render_scene(..., floor_e=...)` accepts one wing floor per star.
- `WCCObservation.psf(k, j=0)`: rendered PSF per sub-grid factor and PSF member.
- `WCCObservation` and `simulate_field` render position-dependent PSFs (an object with
  `weighted_members`) member by member; plain PSFs render exactly as before.
- New class `wcc_sim.Detector(sim)` (module `wcc_sim.detectors`): the detector behind the
  optics. `respond(light_e)` is its response to the light (identity for now; later charge
  diffusion, flat field); `read_out(sources_e, exptime, n_reads, rng, add_noise=True,
  sky=None)` computes `image_clean = respond(sources + sky * t) + dark * t`, then
  saturation, Poisson and read noise and ADU, as `add_noise_and_digitize` did.
  `render.add_noise_and_digitize` is now a wrapper of `Detector(sim).read_out` (same
  results). `WCCObservation` (attribute `detector`) and `simulate_field` read out through
  `Detector`; output unchanged.
- `wcc_sim.simulate_grating_field` (module `wcc_sim.grating`): full-frame slitless
  grating images of a Gaia field on the IMX455 or the HWK4123, built on
  `wcc_etc.grating` (under development there; the design is provisional). The blue
  half (350-700 nm) is left of the split column and disperses along +x, the red half
  (600-1100 nm) is right of it and disperses along +y. A star closer to the split
  than the beam radius on the grating (620 px on the IMX455) gets both spectra, each
  scaled by the fraction of its beam on that half; the sky rate changes across the
  split the same way. One dispersed template per spectral type and half, scaled by
  G. New header cards GRATING, GRSPLITX, GRBEAMR, GRDISP, GRORDERS, SKYBLUE, SKYRED
  and CAT column `blue_fraction`. Needs wcc_etc >= 0.1.2.
- Memory guard for image simulations (part of #57): before resampling,
  `WCCObservation.memory_estimate()` estimates peak memory usage during
  resampling and PSF convolution (depends on the PSF stamp size) conservatively.
  For the resampling stage, memory usage depends on footprint on the detector,
  the input image size, and the sub-grid (supersampling) factor k; the
  conservative approx. requirements are 9 float64 per sub-pixel and 14 per input
  pixel. For the PSF convolution, memory usage depends on footprint padded by
  the stamp size. The `max_memory_gb` limit considers resampling and convolution
  per component (plus already computed results). If the estimate is above
  `max_memory_gb` (default 8 GB, on `WCCObservation` and `simulate_image`) a
  `wcc_sim.MemoryLimitError` (subclass of `MemoryError`) with relevant
  information is raised. Setting `max_memory_gb` to `None` turns the memory
  check off.
- New method `ExtendedComponent.memory_estimate()`: returns `None` by default
  (component not checked against `max_memory_gb`) or an
  `extended.MemoryEstimate`; subclasses may override it.
  `SkyImageComponent` overrides it; the formula is in
  `resample.resample_peak_bytes()`. `WCCObservation` adds
  `render.render_peak_bytes()` for PSF convolution.
- Validation of `max_memory_gb`; now raising `TypeError`/`ValueError` if not
  `None` or a positive finite number.

## 0.1.1 (2026-10-25)

- `wcc_sim.GalSimComponent`: an extended source described by any
  `galsim.GSObject` (bulge+disk sums, shears, RealGalaxy), normalized by
  `total_mag`/`template`/`ebv` like `SersicComponent` and rendered through the
  same PSF convolution.
- `wcc_sim.ImageComponent`: a calibrated sky image with a WCS (HST drizzled
  mosaics in e-/s with an AB zero point) reprojected onto the frame with
  `reproject`, surface brightness conserved, each pixel treated as an
  AB-flat source (`starflux.rate_for_ab`). `wcc_sim.phangs` lists, downloads
  (once, into `~/.cache/wcc_sim/phangs`) and loads PHANGS-HST mosaics as
  ImageComponents, mapping WCC g/r/i to F435W-or-F438W/F555W/F814W.
- galsim and reproject are an optional extra: `pip install wcc-sim[galaxies]`.
- `wcc_sim.empty_catalog()`: public way to skip the Gaia query (previously
  the private `catalog._empty_table`).
- A missing `galsim` or `reproject` now raises an ImportError naming the
  `galaxies` extra instead of a bare ModuleNotFoundError.
- Tutorial notebook `11_galaxies_phangs`: full-frame g/r/i WCC images of
  NGC 1300 and NGC 4321 from PHANGS-HST and a colour composite.
- `wcc_sim.simulate_image`: simulate a WCC exposure of a sky image (FITS with a
  celestial WCS and physical `BUNIT`: Jy/pixel, Jy/arcsec2, MJy/sr, F_lambda or
  electron/s), e.g. a POLARIS radiative-transfer model. The image is resampled
  flux-conservingly (`reproject_exact`) onto a detector-aligned k x k sub-grid
  and PSF-convolved per sub-pixel phase (`render.render_subgrid`, identical to
  one `add_star` per sub-pixel), so compact structure finer than the detector
  pixel (a planet next to its star) is kept. Built from public pieces:
  `SkyImageComponent` (validated image, `fitsimage.ImageInput`),
  `detector_frame` (pointing with `offset_arcsec` and `pa`) and
  `WCCObservation` (`rate_image()`, noiseless e-/s; `expose()`, noise and
  saturation, returning a `SimulatedField`).
- FITS output of image simulations: a `COMP` table (one row per component) and
  the SCI cards `PNTSRC`, `CEN_RA`/`CEN_DEC`, `OFFSRA`/`OFFSDEC`, `IMGTOT`,
  `IMGRATE`, `IMGSUBK`, `IMGBUNIT`, `FLUXORIG`, `FLUXJY`, `FLUXFLAM`,
  `FLUXBAND`, `BANDPIV`, `BANDWID`. `fluxrate.band_fluxes` converts a count
  rate back to the flux in the detector band.
- `simulate_field(..., offset_arcsec=(dRA, dDec))`: offset pointing (e.g.
  dithers), applied on the sky before `pa`; the default (0, 0) gives the same
  output as before.
- `render.unit_stamp`: the PSF stamp construction factored out of `add_star`
  so stars and images use the same stamp; stars are rendered bit-identically.
- Optional extra `pip install wcc-sim[image]` (reproject, without galsim); the
  `test` extra now includes reproject.
- Tutorial notebook `12_image_sources`: a synthetic star + inclined ring +
  planet image through each step, with flux-conservation checks.
- `psf.centroid_offset` no longer uses a matrix product, which on macOS
  (Accelerate BLAS) emitted spurious RuntimeWarnings; tutorials 01/02/03/05/08/09
  re-executed without them (#54).

## 0.1.0 (2026-10-12)

First public release (PyPI). 0.1.0rc1 went to TestPyPI the same day.

### Packaging
- `wcc_etc>=0.1.0` is a declared dependency (it is on PyPI since 0.1.0),
  imported through its public `KIND_NAMES` and `SENSORFILTER_FOCUS` names, and
  `wcc_sim.require_wcc_etc()` turns a missing or too-old wcc_etc into a readable
  ImportError. CI installs wcc-etc from PyPI and a second job builds the wheel
  from the checkout, installs it into an empty venv and runs an offline
  simulation. Tagged `v*` pushes publish to TestPyPI, and final tags to PyPI, by trusted
  publishing.

### Simulator (`wcc_sim`)
- `simulate_field`: Gaia DR3 cone search (cached on disk, astrometry
  propagated to the observation epoch, XHIP bright-star supplement), wcc-etc
  count rates per spectral template, oversampled PSF rendering with sub-pixel
  placement, the ETC noise model with full-well and ADC saturation, and a
  multi-extension FITS product (`SCI`, `SATMASK`, `CAT`, `CLEAN`) with a TAN
  WCS.
- PSF modes: in-focus Airy at each star's effective wavelength, +1/+2-wave
  Zemax Huygens defocus, optional Gaussian jitter, spectrum-weighted
  chromatic PSFs.
- Analytic diffraction-wing extension beyond the PSF stamp, and the measured
  scattered-light halo (azimuthally averaged stray-light profile) as an
  additive term that reaches across the whole array.
- Extended sources: analytic Sersic components with reddening.
- Detectors: Sony IMX455 (`zwo:*`) and Hamamatsu HWK4123 qCMOS (`qcmos:*`,
  selectable gain mode); the per-frame saturation ceiling is recorded as
  `SATLEVEL`.
- `wcc-sim` command line.

### Photometry (`wcc_phot`)
- Differential aperture and PSF photometry on a series of frames: target and
  reference selection, per-frame centroiding, quality flags, relative light
  curve, one-page diagnostic report, live viewer.
- `wcc-phot` command line.

### Plotting
- `.plot_*` methods on `SimulatedField` (`plot`, `plot_cutout`,
  `plot_psf_profile`, `plot_satmask`, `psf_report`) and `PhotometryResult`
  (`plot`, `plot_lightcurve`, `plot_field`, `plot_binned_rms`,
  `plot_raw_fluxes`, `plot_rms_vs_mag`, `plot_centroids`, `plot_background`,
  `report`), each taking `ax=None` and returning the axes. The report panels
  behind them are public functions in `wcc_sim.psfreport` and
  `wcc_phot.report`; `wcc_sim.plotting` adds `plot_image`, `plot_stamp`,
  `plot_radial_profile`, `plot_encircled_energy` for plain arrays and ships
  the house style as `plot_default.mplstyle` (no user-installed style needed).
- Tutorial `10_plotting.ipynb`; the other notebooks use the methods.

### Validation
- TRAPPIST-1b transit recovery and M101 Cepheid period-luminosity scripts.
- Monte Carlo cross-check of the wcc-etc signal and noise prediction against
  simulated frames (`tests/test_etc_crosscheck.py`).

### Fixes from the September 2026 audit
- qCMOS saturation ceiling (#17), Gaia synchronous-query truncation (#19),
  in-focus PSF wavelength (#20), synthetic BP-RP to template table with
  colour-interpolated rates (#21), input validation and edge cases (#22),
  catalog masks and spherical matching (#10), light-curve guards (#12),
  defocus PSF centring (#18, with wcc-etc), one delivered-frame contract
  `(ADU - bias) * gain` for objects and files (#11), recorded seed for
  unseeded runs and a stale-Gaia-cache warning (#24).

### Documentation
- Docs site carries the Schmidt Observatory System logo and the stock Read the
  Docs theme (the Schmidt Sciences stylesheet was never loaded). New glossary
  page; the index opens in plain words; the concepts diagram names each stage
  in words with the module beside it; the quickstart uses `field.plot()`; the
  installation page lists the extras and no longer claims a wcc-etc 0.6.0
  floor; the tutorials no longer name a personal conda kernel. Tutorial 01 is
  split into a short `01_getting_started` and a `02_verification` that holds
  the assertions; the other tutorials are renumbered 03 to 10.
- The packaged scatter profile, its module docstring and the `SCATFILE`
  header card label the halo as the wcc-etc 450 nm scatter map instead of
  naming the ray-trace run. `CITATION.cff` removed.
