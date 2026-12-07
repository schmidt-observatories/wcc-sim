"""Mock WCC deep-field frame from a real field, by either route of wcc_sim.deepfields.

Run:  python scripts/deepfield_mock.py --route image  [--field goods-n] [--quick] [--plot]
      python scripts/deepfield_mock.py --route sersic [--ra .. --dec ..] [--quick] [--plot]
(network needed on first run; the data are cached in ~/.cache/wcc_sim/deepfields)

--route image  (route 1, preferred): the HST image of the field in the band
               closest to the WCC filter (from_image.hst_component), with HST's
               own exposure time unless --exptime is given; the stars are in the
               image, so Gaia is off.
--route sersic (route 2): every resolved source of the DESI Tractor catalog as a
               Sersic profile (from_catalog.tractor_to_sersic), with the real
               Gaia stars underneath (--no-gaia to leave them out).

The default position is a 52" x 35" frame in GOODS-North, 2' south of the
Hubble Deep Field North (notebook 14), covered by HST and DESI. Writes the
frame (mock_wcc.fits) and, with --plot, the DESI image beside the mock on one
coarse grid (mock_vs_desi.png) to --out-dir.
"""

import argparse
import os
import time
import warnings

import numpy as np

from wcc_sim import detector_frame, empty_catalog, simulate_field
from wcc_sim.deepfields import desi, from_catalog, from_image
from wcc_sim.deepfields.images import bin_image, bin_wcs, grey, regrid

GOODS_N_FRAME = (189.19273, 62.19544)


def plot_comparison(field, ra, dec, band, label, path, bin_factor=16):
    """The DESI image beside the mock frame, both on one coarse pixel grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    binned = bin_image(field.image_e, bin_factor)          # what WCC records, noise included
    coarse_wcs = bin_wcs(field.wcs, bin_factor)
    size = 1.1 * max(field.image_e.shape) * field.params.get("plate_scale_mas", 16.87) / 1000.0
    ref, ref_wcs = desi.fetch_cutout(ra, dec, size, band=band)
    ref_on_grid = regrid(ref, ref_wcs, coarse_wcs, binned.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2 * binned.shape[0] / binned.shape[1] + 0.6))
    for ax, img, title in ((axes[0], ref_on_grid, f"DESI (Legacy Surveys DR10) {band}"),
                           (axes[1], binned, f"mock WCC: {label}")):
        ax.imshow(grey(img), origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.set(title=title, xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--route", choices=("image", "sersic"), required=True)
    ap.add_argument("--ra", type=float, default=GOODS_N_FRAME[0])
    ap.add_argument("--dec", type=float, default=GOODS_N_FRAME[1])
    ap.add_argument("--field", default="goods-n", help="HST field of --route image (hst.list_fields())")
    ap.add_argument("--sensorfilter", default="zwo:r")
    ap.add_argument("--exptime", type=float, default=None,
                    help="seconds; default: HST's exposure (image), 3600 (sersic)")
    ap.add_argument("--frame-s", type=float, default=940.0, help="seconds per WCC frame of the stack")
    ap.add_argument("--pa", type=float, default=0.0, help="detector rotation, deg E of N")
    ap.add_argument("--max-mag", type=float, default=None,
                    help="sersic: drop galaxies fainter than this AB mag in the WCC band")
    ap.add_argument("--quick", action="store_true", help="1024 x 1024 subarray instead of 2048 x 3072")
    ap.add_argument("--no-gaia", action="store_true", help="sersic: galaxies only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache-dir", default=None, help="default: ~/.cache/wcc_sim/deepfields")
    ap.add_argument("--out-dir", default="deepfield_out")
    ap.add_argument("--plot", action="store_true", help="also fetch the DESI image and compare")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    shape = (1024, 1024) if args.quick else (2048, 3072)
    frame = detector_frame(args.sensorfilter, (args.ra, args.dec), pa=args.pa, shape=shape)
    ny, nx = frame.shape

    t0 = time.time()
    if args.route == "image":
        comp, t_hst = from_image.hst_component(frame, args.field, cache_dir=args.cache_dir)
        comps, catalog, exptime = [comp], empty_catalog(), args.exptime or t_hst
        label = f"{from_image.HST_BAND[args.sensorfilter].upper()} image, {exptime / 3600:.2f} h"
        print(f"HST {from_image.HST_BAND[args.sensorfilter]} of {args.field}: {t_hst / 3600:.2f} h "
              f"({time.time() - t0:.1f} s)")
    else:
        half_diag = 0.5 * np.hypot(nx, ny) * frame.plate_scale_mas / 1000.0
        tractor = desi.fetch_tractor(args.ra, args.dec, half_diag + desi.QUERY_MARGIN_ARCSEC,
                                     cache_dir=args.cache_dir)
        comps, truth = from_catalog.tractor_to_sersic(tractor, frame, args.sensorfilter, max_mag=args.max_mag)
        kinds, counts = np.unique(np.asarray(tractor["type"]).astype(str), return_counts=True)
        print(f"Tractor rows {len(tractor)} ({', '.join(f'{k} {c}' for k, c in zip(kinds, counts))}) "
              f"-> {len(comps)} Sersic components ({time.time() - t0:.1f} s)")
        if not comps:
            raise SystemExit("no resolved Tractor sources in this field (outside the footprint?)")
        truth.write(os.path.join(args.out_dir, "tractor_components.ecsv"), format="ascii.ecsv", overwrite=True)
        catalog, exptime = (empty_catalog() if args.no_gaia else None), args.exptime or 3600.0
        label = f"{len(comps)} Sersic galaxies, {exptime / 3600:.2f} h"

    t0 = time.time()
    n_reads = max(round(exptime / args.frame_s), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        field = simulate_field(args.ra, args.dec, sensorfilter=args.sensorfilter, exptime=exptime,
                               n_reads=n_reads, pa=args.pa, shape=shape, seed=args.seed,
                               extended_sources=comps, catalog=catalog,
                               cache_dir=os.path.join(args.out_dir, "gaia_cache"))
    print(f"simulated {nx} x {ny} px, {n_reads} x {exptime / n_reads:.0f} s, in {time.time() - t0:.1f} s")
    field.write(os.path.join(args.out_dir, "mock_wcc.fits"))
    if args.plot:
        band = args.sensorfilter.split(":")[1]
        plot_comparison(field, args.ra, args.dec, band if band in ("g", "r", "z") else "r", label,
                        os.path.join(args.out_dir, "mock_vs_desi.png"))
    print(f"wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
