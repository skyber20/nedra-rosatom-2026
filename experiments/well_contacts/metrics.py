"""One-to-one point matching: missed contacts cannot disappear from denominators."""
from __future__ import annotations

import numpy as np


def match_points(truth, predicted, tolerance):
    truth, predicted = np.asarray(truth, float), np.asarray(predicted, float)
    if not np.isfinite(tolerance) or tolerance < 0 or not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Finite points and nonnegative tolerance required")
    ti, pi = np.argsort(truth), np.argsort(predicted)
    a, b = truth[ti], predicted[pi]
    # Ordered matching is optimal for absolute one-dimensional distance. First
    # maximize matches, then minimize error; greedy nearest-neighbour can fail.
    scores = [[(0, 0.) for _ in range(len(b)+1)] for _ in range(len(a)+1)]
    action = np.zeros((len(a)+1, len(b)+1), np.uint8)
    for i in range(1, len(a)+1):
        for j in range(1, len(b)+1):
            options = [(scores[i-1][j], 1), (scores[i][j-1], 2)]
            distance = abs(a[i-1]-b[j-1])
            if distance <= tolerance+1e-8:
                count, cost = scores[i-1][j-1]
                options.append(((count+1, cost-distance), 3))
            scores[i][j], action[i, j] = max(options, key=lambda pair: pair[0])
    i, j, pairs = len(a), len(b), []
    while i and j:
        move = action[i, j]
        if move == 3:
            pairs.append((int(ti[i-1]), int(pi[j-1]), float(abs(a[i-1]-b[j-1]))))
            i, j = i-1, j-1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def score_cases(cases, tolerances=(1, 2, 5), presence_tolerance=5):
    """Each case has truth_y/predicted_y; known axes isolate contact finding."""
    cases = list(cases)
    total_truth = sum(len(c["truth_y"]) for c in cases)
    total_predictions = sum(len(c["predicted_y"]) for c in cases)
    result = {"wells": len(cases), "truth_contacts": total_truth, "predicted_contacts": total_predictions,
              "tolerances_px": {}}
    for tolerance in tolerances:
        matched = duplicates = thin_total = thin_found = 0
        errors = []
        for case in cases:
            truth, predicted = case["truth_y"], case["predicted_y"]
            pairs = match_points(truth, predicted, tolerance)
            found_truth = {pair[0] for pair in pairs}
            found_predictions = {pair[1] for pair in pairs}
            matched += len(pairs)
            errors.extend(pair[2] for pair in pairs)
            duplicates += sum(j not in found_predictions and any(abs(y-t) <= tolerance+1e-8 for t in truth)
                              for j, y in enumerate(predicted))
            order = np.argsort(truth)
            for a, b in zip(order[:-1], order[1:]):
                if 0 < truth[b]-truth[a] <= 5+1e-8:
                    thin_total += 1
                    thin_found += a in found_truth and b in found_truth
        precision = matched/total_predictions if total_predictions else 0.
        recall = matched/total_truth if total_truth else 0.
        result["tolerances_px"][str(tolerance)] = {
            "matched": matched, "missed": total_truth-matched,
            "false_predictions": total_predictions-matched, "duplicates_near_truth": duplicates,
            "precision": precision, "recall_all_truth": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.,
            "thin_layers_le5px": thin_total, "thin_layers_both_contacts_found": int(thin_found),
            "thin_layer_recall": thin_found/thin_total if thin_total else None,
            "matched_error_px": {"count": len(errors), "mean": float(np.mean(errors)) if errors else None,
                                 "median": float(np.median(errors)) if errors else None,
                                 "p95": float(np.percentile(errors, 95)) if errors else None},
        }
    negatives = [c for c in cases if not c["truth_y"]]
    result["negative_wells"] = len(negatives)
    result["false_predictions_on_negative_wells"] = sum(len(c["predicted_y"]) for c in negatives)
    result["definitions"] = {
        "recall": "one-to-one matched contacts / ALL vector contacts, including occluded contacts",
        "precision": "one-to-one matches / ALL predictions; no output deduplication",
        "duplicate": "unmatched prediction within tolerance of any true contact; included in false predictions",
        "error": "conditional on a one-to-one match within the specified tolerance; misses reported separately",
        "thin_layer": "two consecutive true contacts <=5 source px apart; both must match different predictions",
    }
    result["structure"] = score_structure(cases, presence_tolerance)
    return result


def _presence_counts(matched, truth, predicted):
    missed, extra = truth-matched, predicted-matched
    return {"truth": truth, "predicted": predicted, "matched": matched,
            "missed": missed, "extra": extra,
            "recall": matched/truth if truth else None,
            "precision": matched/predicted if predicted else None,
            # F2 weights a miss four times as strongly as an extra prediction.
            "f2": 5*matched/(5*matched+4*missed+extra) if truth or predicted else 1.}


def score_structure(cases, tolerance=5):
    """Ordered boundary/interval presence, not lithological layer identity.

    A recovered interval needs two distinct, adjacent predicted boundaries.
    Optional bounds_y are known shaft endpoints, not inferred contacts. Without
    bounds only intervals between actual reference contacts are evaluated.
    Disjoint annotation windows must be passed as separate cases.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Finite nonnegative presence tolerance required")
    truth_total = predicted_total = matched_total = 0
    interval_truth = interval_predicted = interval_matched = 0
    thin_total = thin_matched = complete = 0
    errors, details = [], []
    for case in cases:
        truth = sorted(float(y) for y in case["truth_y"])
        predicted = sorted(float(y) for y in case["predicted_y"])
        raw_predicted_count = len(predicted)
        bounds = case.get("bounds_y")
        outside = 0
        if bounds is not None:
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError("Finite ordered shaft bounds required")
            if any(not bounds[0] < y < bounds[1] for y in truth):
                raise ValueError("Reference contacts must be inside supplied shaft bounds")
            if not np.isfinite(predicted).all():
                raise ValueError("Finite predictions required")
            predicted = [y for y in predicted if bounds[0] < y < bounds[1]]
            outside = raw_predicted_count-len(predicted)
        pairs = match_points(truth, predicted, tolerance)
        if any(b <= a for a, b in zip(truth, truth[1:])):
            raise ValueError("Reference contacts must be distinct")
        truth_total += len(truth)
        predicted_total += raw_predicted_count
        matched_total += len(pairs)
        errors.extend(error for _, _, error in pairs)
        mapping = {i: j for i, j, _ in pairs}
        if bounds is not None:
            mapping = {i+1: j+1 for i, j in mapping.items()}
            mapping.update({0: 0, len(truth)+1: len(predicted)+1})
            truth = [float(bounds[0])]+truth+[float(bounds[1])]
            predicted = [float(bounds[0])]+predicted+[float(bounds[1])]
        recovered = []
        for i in range(len(truth)-1):
            j = mapping.get(i)
            found = (j is not None and mapping.get(i+1) == j+1
                     and predicted[j+1] > predicted[j]+1e-8)
            if found:
                recovered.append(i)
            if truth[i+1]-truth[i] <= 5+1e-8:
                thin_total += 1
                thin_matched += bool(found)
        n_truth, n_predicted = max(0, len(truth)-1), max(0, len(predicted)-1)+outside
        interval_truth += n_truth
        interval_predicted += n_predicted
        interval_matched += len(recovered)
        # Endpoints do not hide missing/extra contacts, including negative cases.
        is_complete = (len(pairs) == len(case["truth_y"]) == len(case["predicted_y"])
                       and len(recovered) == n_truth == n_predicted)
        complete += is_complete
        details.append({"id": case.get("id"), "contacts_matched": len(pairs),
                        "intervals_truth": n_truth, "intervals_predicted": n_predicted,
                        "intervals_recovered": len(recovered), "complete": is_complete,
                        "out_of_range_predictions_counted_extra": outside,
                        "known_shaft_endpoints_used": bounds is not None})
    return {"tolerance_px": tolerance,
            "contacts": _presence_counts(matched_total, truth_total, predicted_total),
            "intervals": _presence_counts(interval_matched, interval_truth, interval_predicted),
            "thin_intervals_le5px": {"truth": thin_total, "recovered": thin_matched},
            "complete_profiles": complete, "profiles": len(details),
            "matched_position_error_px": {"mean": float(np.mean(errors)) if errors else None,
                                           "p95": float(np.percentile(errors, 95)) if errors else None},
            "cases": details, "full_lithology_and_ore_well_error": None,
            "definition": "Two ordered distinct adjacent predicted boundaries within tolerance preserve an interval; extra boundaries split it. Each out-of-shaft prediction is an extra contact and interval, never silently clipped. No lithology/ore labels are available, so this is only a structural proxy. Partial windows are not whole wells."}
