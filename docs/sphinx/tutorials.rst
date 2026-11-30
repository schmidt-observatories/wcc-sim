Tutorials
=========

These tutorials are runnable Jupyter notebooks from the ``notebooks/``
directory of the repository, rendered here with their saved outputs. Each one
is self-contained. Download it and run it interactively to experiment. The
Gaia queries they perform are cached in ``notebooks/gaia_cache/``, so they
run offline.

Start with the first two: notebook 01 simulates a field and shows the standard
views in a few minutes, and notebook 02 checks that the images behave like
data. The rest each cover one topic.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Notebook
     - What it covers
   * - :doc:`notebooks/01_getting_started`
     - Simulate a full frame, overlay the Gaia catalog, compare the three
       PSF modes on one star, and write the FITS file.
   * - :doc:`notebooks/02_verification`
     - The checks: PSF peak ordering, astrometric residuals, photometric
       closure on the ETC rates, noise statistics, saturation flags, and the
       FITS round trip. Every section ends in an assertion.
   * - :doc:`notebooks/03_psf_focus_modes`
     - The three PSF modes (in-focus Airy, +1/+2-wave defocus), stamp
       sizes, oversampling, and the effect of jitter.
   * - :doc:`notebooks/04_detectors_and_filters`
     - The two detectors (IMX455 vs qCMOS), sensorfilter keys, and how
       Gaia photometry maps to spectral types and count rates.
   * - :doc:`notebooks/05_noise_and_saturation`
     - The ETC noise model step by step, ``n_reads`` semantics, per-pixel
       saturation masks, and the windowed per-star ``saturated`` flag.
   * - :doc:`notebooks/06_astrometry_and_catalogs`
     - The TAN WCS, position angles, injecting your own catalog, and
       astrometric round-trip checks.
   * - :doc:`notebooks/07_cli_and_fits`
     - The ``wcc-sim`` command line and the multi-extension FITS output,
       read back with astropy.
   * - :doc:`notebooks/08_psf_wings`
     - The analytic PSF wing extension: before/after images at hard
       stretch, the fitted power-law wing models, seam smoothness at the
       old stamp edge, and how the wings change the encircled energy.
   * - :doc:`notebooks/09_wcc_phot_photometry`
     - The ``wcc_phot`` differential photometry pipeline: target +
       reference selection, per-frame centroiding, aperture vs PSF
       fluxes, the relative light curve, and the live viewer hook.
   * - :doc:`notebooks/10_plotting`
     - Every ``.plot_*`` method once: images with catalog and saturation
       overlays, cutouts, the PSF radial profile, stamps and encircled
       energy, and the photometry panels, all with ``ax=``.
   * - :doc:`notebooks/11_galaxies_phangs`
     - Full-frame g, r, i images of two real galaxies (NGC 1300, NGC 4321)
       from PHANGS-HST mosaics via ``ImageComponent``, written as FITS, and
       a Lupton colour composite. Downloads ~3 GB of HST data on first
       run and takes a few minutes; see :doc:`user_guide/galaxies`.
   * - :doc:`notebooks/12_image_sources`
     - Simulate a sky image (star, inclined ring, planet) instead of a
       catalog: ``SkyImageComponent``, flux to count rate, ``detector_frame``
       with offset and position angle, flux-conserving resampling,
       ``WCCObservation`` (PSF, wings, halo), exposures, ``simulate_image``,
       the FITS header and COMP table, and several components.
   * - :doc:`notebooks/13_slitless_grating`
     - *Under development; parameters and results are provisional.* Slitless
       grating spectroscopy, explained from the grating equation:
       orders and where each wavelength lands, the blue and red halves, the
       transition zone at the split, a noise check against the exposure time
       calculator, a full-frame field, and the header cards an extraction
       needs. See :doc:`user_guide/grating`.
   * - :doc:`notebooks/14_grating_scattered_light`
     - *Under development; parameters and results are provisional.* Scattered
       light behind the grating: core, diffraction wing and halo;
       why the wing and halo are dispersed; how they compare with the sky and
       what they cost a faint neighbour; a star in one half lighting the
       other; ``scatter_index``; and how the far field is computed on nested
       grids, checked against the direct sum.

.. toctree::
   :maxdepth: 1
   :hidden:

   notebooks/01_getting_started
   notebooks/02_verification
   notebooks/03_psf_focus_modes
   notebooks/04_detectors_and_filters
   notebooks/05_noise_and_saturation
   notebooks/06_astrometry_and_catalogs
   notebooks/07_cli_and_fits
   notebooks/08_psf_wings
   notebooks/09_wcc_phot_photometry
   notebooks/10_plotting
   notebooks/11_galaxies_phangs
   notebooks/12_image_sources
   notebooks/13_slitless_grating
   notebooks/14_grating_scattered_light
