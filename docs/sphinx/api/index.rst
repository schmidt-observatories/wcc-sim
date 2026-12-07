API reference
=============

This reference is generated automatically from the docstrings in the source.
It is organized by module. The public entry points are re-exported at the top
level of the ``wcc_sim`` package, so ``wcc_sim.simulate_field`` and
``wcc_sim.pipeline.simulate_field`` are the same function. The photometry
package ``wcc_phot`` has its own page at the end.

Top-level public API
--------------------

.. currentmodule:: wcc_sim

.. autosummary::
   :nosignatures:

   simulate_field
   simulate_grating_field
   SimulatedField

Modules
-------

.. toctree::
   :maxdepth: 2

   pipeline
   catalog
   brightcat
   astrometry
   starflux
   psf
   chromatic
   wings
   scatter
   render
   extended
   grating
   phangs
   deepfields
   detectors
   wcsutil
   fitswriter
   plotting
   psfreport
   cli
   wcc_phot
