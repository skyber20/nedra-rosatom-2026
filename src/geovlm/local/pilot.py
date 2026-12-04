import argparse
import hashlib
import time
from pathlib import Path

from geovlm.storage import read_json, write_json

from .boundaries import detect_contacts
from .overlay import render_overlay
from .raster import Axis, load_raster
from .scoring import contact_scores, pool_contacts, rock_scores
from .textures import WellTextures, gallery


def _intervals(rows, axis):
    top = axis.collar[1]
    for row in rows:
        bottom = row["bottom_y"] if "bottom_y" in row else axis.y_at(row["base_elevation_m"])
        if not top < bottom <= axis.toe[1]:
            raise ValueError(f"Out-of-order interval or outside axis: {top}, {bottom}")
        yield top, bottom, row
        top = bottom


def run(fixtures: Path, output: Path, tolerance_m: float, tolerance_px: float, variant="filtered"):
    if tolerance_m <= 0 or tolerance_px <= 0:
        raise ValueError("Tolerances must be positive")
    start = time.perf_counter()
    files = {k: fixtures / f"{k}.json" for k in ("axes", "legend", "manual", "organizer")}
    specs = {k: read_json(p) for k, p in files.items()}
    sheet, legend = load_raster(specs["axes"]), load_raster(specs["legend"])
    axes = {k: Axis(**v) for k, v in specs["axes"]["wells"].items()}
    refs = {k: specs[k]["wells"] for k in ("manual", "organizer")}
    output.mkdir(parents=True, exist_ok=True)
    timings = {"read_inputs_s": time.perf_counter() - start}
    t = time.perf_counter()
    samples = gallery(legend, specs["legend"])
    wells = {}
    horizon = specs["axes"]["horizon"]
    for number, axis in axes.items():
        matcher = WellTextures(sheet, axis, samples, legend, specs["legend"]["markers"], variant == "filtered")
        classified = {}
        for name, reference in refs.items():
            classified[name] = [dict(**matcher.classify(a, b), expected=row)
                                for a, b, row in _intervals(reference[number], axis)]
        wells[number] = {"textures": classified, "axis": specs["axes"]["wells"][number],
                         "metres_per_pixel": axis.metres_per_pixel,
                         "control_horizon_error_m": axis.elevation(horizon["y"]) - horizon["elevation_m"]}
    timings["classify_both_references_s"] = time.perf_counter() - t
    t = time.perf_counter()
    for number, axis in axes.items():
        # This stage receives neither interval boundaries, the legend, nor the reference horizon.
        wells[number]["detected"] = detect_contacts(sheet, axis, filtered=variant == "filtered")
    timings["detect_both_wells_s"] = time.perf_counter() - t
    scores = {}
    for name in refs:
        for number, axis in axes.items():
            intervals = wells[number]["textures"][name]
            contact_y = [row["bottom_y"] for row in intervals if row["bottom_y"] < axis.toe[1]]
            end_y = intervals[-1]["bottom_y"]
            comparison = {key: contact_scores(contact_y, wells[number]["detected"], axis, tol, end_y)
                          for key, tol in (("pixels", tolerance_px), ("metres", tolerance_m / axis.metres_per_pixel))}
            wells[number].setdefault("contact_comparison", {})[name] = comparison
            wells[number].setdefault("rock_scores", {})[name] = rock_scores(intervals)
        scores[name] = {"rocks": rock_scores([r for w in wells.values() for r in w["textures"][name]]),
                        "boundaries": {key: pool_contacts([w["contact_comparison"][name][key] for w in wells.values()])
                                       for key in ("pixels", "metres")}}
    for number, axis in axes.items():
        manual = [dict(y=r["bottom_y"]) for r in refs["manual"][number] if r["bottom_y"] != axis.toe[1]]
        organizer = [r["bottom_y"] for r in wells[number]["textures"]["organizer"]]
        wells[number]["manual_vs_organizer"] = contact_scores(
            organizer, manual, axis, tolerance_m / axis.metres_per_pixel, organizer[-1])
    agreement = pool_contacts([w["manual_vs_organizer"] for w in wells.values()])
    render_overlay(sheet, legend, axes, wells, output / "overlay.png", tolerance_m)
    timings["total_through_render_s"] = time.perf_counter() - start
    report = {"fixture_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
              "raster_sha256": {k: specs[k]["sha256"] for k in ("axes", "legend")},
              "variant": variant, "tolerance_m": tolerance_m, "tolerance_px": tolerance_px,
              "candidate_rocks": len(samples),
              "timings": timings, "scores": scores, "manual_vs_organizer": agreement, "wells": wells}
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Сравнить штриховки и найти контакты на заданных стволах")
    parser.add_argument("--fixtures", type=Path, default=Path("benchmarks/local/folder3"))
    parser.add_argument("--output", type=Path, default=Path("runs/local-7350-7351"))
    parser.add_argument("--tolerance-m", type=float, default=0.5)
    parser.add_argument("--tolerance-px", type=float, default=3)
    parser.add_argument("--variant", choices=("raw", "filtered"), default="filtered")
    args = parser.parse_args()
    report = run(args.fixtures, args.output, args.tolerance_m, args.tolerance_px, args.variant)
    for key, scores in report["scores"].items():
        rocks, contacts = scores["rocks"]["all"], scores["boundaries"]["metres"]
        print(f"{key}: base {rocks['base_top1']}, full {rocks['full_top1']}, "
              f"contacts {contacts['matched']}/{contacts['reference']}, extra {contacts['extra']}")
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
