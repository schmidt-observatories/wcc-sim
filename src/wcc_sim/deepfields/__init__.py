"""Deep fields for WCC from what real fields contain.

A mock WCC deep field needs galaxies. This subpackage builds them from
existing data of real fields, in one of two ways (routes), and fetches the
data and the reference images to compare the result with.

**Routes: how the mock's sources are made**

========================  ===============================================================
module                    sources
========================  ===============================================================
:mod:`.from_image`        **Route 1, preferred.** The pixels of a real image (HST): sky
                          removed, noise away from sources masked, reprojected into the
                          WCC frame as an ``ImageComponent``. Keeps every real structure;
                          limited to the input's resolution and depth.
:mod:`.from_catalog`      **Route 2.** Each source of a catalog (DESI Tractor, 3D-HST)
                          drawn as a model profile (``SersicComponent``). Noise-free and
                          editable; smooth profiles, catalog depth.
========================  ===============================================================

Still to come: GalSim profiles and HST Sersic fits in route 2, and
images of hydrodynamical simulations as a third route.

**Data and pictures**

========================  ===============================================================
:mod:`.hst`               CANDELS, UVCANDELS and GOODS cutouts by byte-range reads,
                          exposure times, the 3D-HST catalog
:mod:`.desi`              DESI imaging (Legacy Surveys) cutouts, the Tractor catalog,
                          DESI spectra
:mod:`.images`            one surface-brightness unit (nanomaggies/arcsec^2) for HST,
                          DESI and WCC; binning and regridding; colour and greyscale
                          pictures
========================  ===============================================================

    from wcc_sim import detector_frame, empty_catalog, simulate_field
    from wcc_sim.deepfields import from_image
    frame = detector_frame("zwo:r", (189.19273, 62.19544), shape=(2048, 3072))
    comp, t_hst = from_image.hst_component(frame, "goods-n")
    field = simulate_field(*frame.pointing, sensorfilter="zwo:r", exptime=t_hst, shape=frame.shape,
                           extended_sources=[comp], catalog=empty_catalog())

Downloads are cached in ``~/.cache/wcc_sim/deepfields`` (:func:`cache_dir`;
``$WCC_SIM_DEEPFIELDS_CACHE`` or ``cache_dir=`` move it). Network access is
needed on first use; regridding needs ``reproject`` (``pip install
wcc-sim[galaxies]``) and DESI spectra ``sparclclient``.
``scripts/deepfield_mock.py`` runs either route from the command line.
"""

from ._common import cache_dir, match_catalog  # noqa: F401
