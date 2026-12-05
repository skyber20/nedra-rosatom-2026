from math import dist
from statistics import mean

from geovlm.evaluation.metrics import match_intervals
from geovlm.storage import read_json

from .boundaries import detect_contacts
from .raster import Axis
from .scoring import pool_contacts


def _associate(gold, wells, radius):
    """Collar position pairs detections even when the printed ID is wrong or repeated."""
    edges = sorted((dist(g["near_collar"], w["collar"]), i, j)
                   for i, g in enumerate(gold) for j, w in enumerate(wells))
    pairs, used = {}, set()
    for distance, i, j in edges:
        if distance <= radius and i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    return pairs


def _contacts(targets, contacts, ref_axis, tolerance, lower_limit=None):
    # Pair in metres: predicted heights use the predicted scale, references use their own.
    expected = [{"elevation_m": z} for z in targets]
    candidates = [c for c in contacts if lower_limit is None or c["elevation_m"] >= lower_limit-tolerance]
    matches = match_intervals(expected, candidates, ("elevation_m",), tolerance)
    pairs = []
    for i, j in matches:
        target, actual = targets[i], candidates[j]
        pairs.append({"expected_m": target, "actual_m": actual["elevation_m"], "actual_y": actual["y"],
                      "error_m": abs(target-actual["elevation_m"]),
                      "error_px": abs(ref_axis.y_at(target)-actual["y"])})
    used_i, used_j = {p[0] for p in matches}, {p[1] for p in matches}
    return {"pairs": pairs, "missed_y": [ref_axis.y_at(v) for i, v in enumerate(targets) if i not in used_i],
            "extra_y": [v["y"] for j, v in enumerate(candidates) if j not in used_j]}


def _compare_anchors(image, well, reference, horizon, visible, organizer, tolerance):
    manual = Axis(**reference)
    baseline = detect_contacts(image, manual)
    detected = well["contacts"] if well and well["contacts"] is not None else []
    comparisons = {}
    visible_y = [v["bottom_y"] for v in visible if v["bottom_y"] < manual.toe[1]]
    for name, targets, floor in (
        ("visible", [manual.elevation(y) for y in visible_y], None),
        ("organizer", [v["base_elevation_m"] for v in organizer], organizer[-1]["base_elevation_m"]),
    ):
        comparisons[name] = {key: _contacts(targets, obs, manual, tolerance, floor)
                             for key, obs in (("manual_axis", baseline), ("auto_axis", detected))}
    result = {"contacts": comparisons, "calibration": None}
    if well and well["status"] == "measured":
        auto = Axis(well["collar"], well["toe"], well["collar_m"], well["depth_m"])
        deltas = [abs(auto.elevation(y)-manual.elevation(y)) for y in visible_y]
        result["calibration"] = {
            "reference_axis": reference, "collar_distance_px": dist(auto.collar, manual.collar),
            "toe_distance_px": dist(auto.toe, manual.toe), "depth_error_m": auto.depth_m-manual.depth_m,
            "reference_metres_per_pixel": manual.metres_per_pixel, "auto_metres_per_pixel": auto.metres_per_pixel,
            "scale_change_pct": 100*(auto.metres_per_pixel/manual.metres_per_pixel-1),
            "control_horizon_error_m": auto.elevation(horizon["y"])-horizon["elevation_m"],
            "manual_horizon_error_m": manual.elevation(horizon["y"])-horizon["elevation_m"],
            "same_contacts_mae_m": mean(deltas) if deltas else None,
            "same_contacts_max_m": max(deltas, default=None), "same_contacts_count": len(deltas)}
    return result


def evaluate(image, result, case, fixture_dir, tolerance=0.5):
    gold, wells = case["wells"], result["wells"]
    # These are approximate preview clicks used only to assign identities.
    pairs = _associate(gold, wells, max(12, image.width*0.005))
    rows = []
    for i, g in enumerate(gold):
        w = wells[pairs[i]] if i in pairs else {}
        rows.append({"expected": g, "observation_index": pairs.get(i), "found": w.get("number"),
                     "status": w.get("status", "missing"), "observed_collar_m": w.get("collar_m"),
                     "observed_depth_m": w.get("depth_m"),
                     "number_exact": w.get("number") == g["number"],
                     "collar_exact": w.get("collar_m") == g["collar_m"],
                     "depth_exact": w.get("depth_m") == g["depth_m"]})
    summary = {"reference": len(gold), "located": len(pairs), "extra": len(wells)-len(pairs),
               "measured": sum(i in pairs and wells[pairs[i]]["status"] == "measured" for i in range(len(gold))),
               "number_exact": sum(r["number_exact"] for r in rows),
               "collar_exact": sum(r["collar_exact"] for r in rows),
               "depth_exact": sum(r["depth_exact"] for r in rows),
               "all_three_exact": sum(r["number_exact"] and r["collar_exact"] and r["depth_exact"] for r in rows)}
    output = {"source": case["source"], "summary": summary, "rows": rows}
    if "calibration" in case:
        files = {k: read_json(fixture_dir/v) for k, v in case["calibration"].items()}
        checks = {}
        for i, g in enumerate(gold):
            number = g["number"]
            if number in files["axes"]["wells"]:
                checks[number] = _compare_anchors(
                    image, wells[pairs[i]] if i in pairs else None, files["axes"]["wells"][number],
                    files["axes"]["horizon"], files["manual"]["wells"][number], files["organizer"]["wells"][number],
                    tolerance)
        output.update(calibration_checks=checks, tolerance_m=tolerance)
        output["contact_summary"] = {
            name: {mode: pool_contacts([c["contacts"][name][mode] for c in checks.values()])
                   for mode in ("manual_axis", "auto_axis")} for name in ("visible", "organizer")}
    return output
