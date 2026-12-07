"""Runnable analytic benchmark and external freeform-pair adapter."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .detector import Detector
from .sampling import uniform_launches
from .sequence import Interface, plane, trace_sequence


def slab_batch(xy):
    """A 5 mm air/glass/air slab at 20 degrees with a 25 mm detector."""
    angle = np.deg2rad(20.)
    direction = np.array([np.sin(angle), 0., np.cos(angle)])
    normal = (0, 0, 1)
    glass = 1.5
    interfaces = (Interface(plane((0, 0, 0), normal), 1, glass),
                  Interface(plane((0, 0, 5), normal), glass, 1))
    origins = np.column_stack((xy, np.full(len(xy), -10.)))
    hits = trace_sequence(origins, direction, interfaces, detector_z=25.)
    expected = xy.copy()
    expected[:, 0] += 30*np.tan(angle) + 5*np.tan(np.arcsin(np.sin(angle)/glass))
    return hits, expected


def count_bright_rings(xy, curves):
    radius = np.linalg.norm(xy, axis=1)
    phase = np.cos(6*np.arctan2(xy[:, 1], xy[:, 0]))
    edges = curves[:, 0] + phase[:, None]*curves[:, 1]
    return int(np.count_nonzero(((radius >= edges[:, 0]) & (radius <= edges[:, 1])) |
                                ((radius >= edges[:, 2]) & (radius <= edges[:, 3]))))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="seqirrad", description=__doc__)
    commands = parser.add_subparsers(dest="case", required=True)
    slab = commands.add_parser("slab", help="run the analytic oblique glass slab")
    lens = commands.add_parser("exp05", help="trace an externally supplied Experiment 5 lens pair")
    for command in (slab, lens):
        command.add_argument("--power", type=int, default=12, metavar="M", help="emit 2**M equal-power rays")
        command.add_argument("--pixels", type=int, default=128)
        command.add_argument("--seed", type=int, default=5230612)
        command.add_argument("--out", type=Path, required=True, help="directory for counts, map and summary")
    for key in ("s1", "s2", "geometry"):
        lens.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.power <= 30 or args.pixels < 2 or args.seed < 0:
        parser.error("Expected 0 <= power <= 30, pixels >= 2 and seed >= 0")
    slab_case = args.case == "slab"
    if slab_case:
        names = {0: "valid", 1: "missed_surface", 2: "TIR", 3: "invalid_normal", 4: "missed_plane"}
        detector = Detector((10., 14., -2., 2.), args.pixels)
        radius = 1.
    else:
        from .freeform import load_pair, STATUS
        tracer, curves = load_pair(args.s1, args.s2, args.geometry)
        names = STATUS
        detector = Detector((-40., 40., -40., 40.), args.pixels)
        radius = 3.
    counts = np.zeros((args.pixels, args.pixels), dtype=np.int64)
    statuses = np.zeros(max(names) + 1, dtype=np.int64)
    launched = 2**args.power
    bright = 0
    max_error = 0.
    for _, xy in uniform_launches(launched, 8192, radius, args.seed):
        if slab_case:
            hits, expected = slab_batch(xy)
            if not np.all(hits["valid"]):
                raise ArithmeticError("Analytic slab lost a ray")
            max_error = max(max_error, float(np.linalg.norm(hits["target_xy"] - expected, axis=1).max()))
        else:
            hits = tracer.trace_batch(xy, exact=True)
        valid_xy = hits["target_xy"][hits["valid"]]
        statuses += np.bincount(hits["status"], minlength=len(statuses))
        histogram, _, _ = np.histogram2d(valid_xy[:, 1], valid_xy[:, 0],
                                         bins=(detector.yedges, detector.xedges))
        counts += histogram.astype(np.int64)
        if not slab_case:
            bright += count_bright_rings(valid_xy, curves)
    power_fraction = counts / launched
    irradiance = power_fraction / detector.pixel_area
    recorded = int(counts.sum())
    result = dict(case=args.case, launched=launched, seed=args.seed, detector_pixels=args.pixels,
                  status_counts={label: int(statuses[i]) for i, label in names.items()},
                  detector_rays=recorded, valid_outside_detector=int(statuses[0])-recorded,
                  detector_power_fraction=recorded/launched, pixel_area_mm2=detector.pixel_area)
    if slab_case:
        if max_error > 1e-11 or recorded != launched:
            raise ArithmeticError("Analytic slab position or power check failed")
        result["max_hit_error_mm"] = max_error
    else:
        result.update(bright_rays=bright, bright_power_fraction=bright/launched)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"detector.npz", counts=counts, power_fraction=power_fraction,
                        irradiance_per_mm2=irradiance, x_edges_mm=detector.xedges, y_edges_mm=detector.yedges)
    fig = Figure(figsize=(5, 4), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(irradiance, extent=detector.extent, origin="lower", interpolation="nearest")
    ax.set(xlabel="Detector x (mm)", ylabel="Detector y (mm)", title="Normalized irradiance")
    fig.colorbar(im, ax=ax, label="Incident power fraction / mm²")
    fig.savefig(args.out/"irradiance.png", dpi=150)
    summary = json.dumps(result, indent=2, allow_nan=False)
    (args.out/"summary.json").write_text(summary+"\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
