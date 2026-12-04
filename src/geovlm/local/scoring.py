from statistics import mean

from geovlm.evaluation.metrics import match_intervals


def rock_scores(rows):
    """An abstention counts as a miss. Only unknown manual labels leave the denominator."""
    result = {}
    for name, group in (("all", rows), ("compound", [r for r in rows if r["expected"].get("compound")])):
        metrics = {}
        for field in ("base", "full"):
            labeled = [r for r in group if r["expected"]["base"] is not None and
                       (field == "base" or r["expected"]["details"] is not None)]
            for k in (1, 2):
                correct = 0
                for row in labeled:
                    truth = row["expected"]
                    correct += any(c["base"] == truth["base"] and
                                   (field == "base" or set(c["details"]) == set(truth["details"]))
                                   for c in row["candidates"][:k])
                metrics[f"{field}_top{k}"] = {"correct": correct, "total": len(labeled)}
        result[name] = metrics
    result["intervals"] = len(rows)
    result["abstentions"] = sum(not r["candidates"] for r in rows)
    return result


def contact_scores(expected, detected, axis, tolerance_px, end_y):
    within = [d for d in detected if d["y"] <= end_y + tolerance_px]
    matches = match_intervals([{"y": t} for t in expected], within, ("y",), tolerance_px)
    pairs = []
    for i, j in matches:
        target, actual = expected[i], within[j]["y"]
        err = abs(target - actual)
        pairs.append({"expected_y": target, "actual_y": actual, "error_px": err,
                      "error_m": err * axis.metres_per_pixel})
    used_i, used_j = {p[0] for p in matches}, {p[1] for p in matches}
    return {"pairs": pairs, "missed_y": [v for i, v in enumerate(expected) if i not in used_i],
            "extra_y": [d["y"] for j, d in enumerate(within) if j not in used_j],
            "outside_labeled_depth_y": [d["y"] for d in detected if d["y"] > end_y + tolerance_px]}


def pool_contacts(results):
    pairs = [p for r in results for p in r["pairs"]]
    tp, fp, fn = len(pairs), sum(len(r["extra_y"]) for r in results), sum(len(r["missed_y"]) for r in results)
    return {"matched": tp, "reference": tp + fn, "predicted": tp + fp, "extra": fp, "missed": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "mae_px_on_matches": mean(p["error_px"] for p in pairs) if pairs else None,
            "mae_m_on_matches": mean(p["error_m"] for p in pairs) if pairs else None}
