from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from math import isfinite

from .reference import canonical


def _distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _digits(value) -> str:
    if isinstance(value, list):
        return "".join(_digits(v) for v in value)
    return "".join(ch for ch in str(value if value is not None else "").replace(",", ".").replace("−", "-")
                   .replace("–", "-").replace("—", "-") if ch.isdigit() or ch in ".-+")


def _value(value):
    if value is None:
        return None
    value = float(str(value).replace(",", "."))
    if not isfinite(value):
        raise ValueError("Эталонные числа должны быть конечными")
    return value


def _match_intervals(truth, predicted, fields, tolerance):
    """Monotonic one-to-one matching: most matches, then smallest boundary error."""
    m, n = len(truth), len(predicted)
    score = [[(0, 0.0)] * (n + 1) for _ in range(m + 1)]
    action = {}
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            options = [(score[i - 1][j], "skip_gold"), (score[i][j - 1], "skip_prediction")]
            a, b = truth[i - 1], predicted[j - 1]
            required = [k for k in fields if a.get(k) is not None]
            if all(b.get(k) is not None for k in required):
                diffs = [abs(_value(a[k]) - _value(b[k])) for k in required]
                if all(delta <= tolerance for delta in diffs):
                    count, cost = score[i - 1][j - 1]
                    options.append(((count + 1, cost - sum(diffs)), "match"))
            score[i][j], action[i, j] = max(options, key=lambda x: x[0])
    pairs = []
    i, j = m, n
    while i and j:
        step = action[i, j]
        if step == "match":
            pairs.append((i - 1, j - 1))
        if step != "skip_prediction":
            i -= 1
        if step != "skip_gold":
            j -= 1
    return list(reversed(pairs))


@dataclass
class Scores:
    counts: Counter = field(default_factory=Counter)
    errors_m: dict = field(default_factory=lambda: defaultdict(list))
    classes: set = field(default_factory=set)
    correct_classes: set = field(default_factory=set)
    differences: list = field(default_factory=list)
    wells_fully_labeled: bool = True

    def diff(self, case, well, field_name, expected, actual, evidence=None):
        self.differences.append({"case": case, "well": well, "field": field_name, "expected": expected,
                                 "actual": actual, "evidence": evidence})

    def detection(self, name, reference, predicted, matched):
        self.counts[name + "_ref"] += reference
        self.counts[name + "_pred"] += predicted
        self.counts[name + "_matched"] += matched

    def summary(self):
        c = self.counts

        def ratio(a, b):
            return a / b if b else None

        def detection(key):
            ref, pred, matched = (c[key + suffix] for suffix in ("_ref", "_pred", "_matched"))
            return {"reference": ref, "predicted": pred, "matched": matched,
                    "precision": ratio(matched, pred), "recall": ratio(matched, ref),
                    "f1": ratio(2 * matched, ref + pred)}

        chars = c["chars"]
        wells = detection("wells")
        if not self.wells_fully_labeled:
            wells.update(predicted=None, precision=None, f1=None)
        return {
            "wells": wells, "layer_boundaries": detection("layers"),
            "ore_geometry": detection("ore"), "ore_correct_band": detection("ore_band"),
            "printed_ore_rows_exact": detection("captions"),
            "numeric_reference_characters": chars, "numeric_edit_errors": c["edits"],
            "numeric_character_accuracy": max(0.0, 1 - c["edits"] / chars) if chars else None,
            "lithology_accuracy": ratio(c["rock_correct"], c["rock_ref"]),
            "lithology_reference_layers": c["rock_ref"], "lithology_correct_layers": c["rock_correct"],
            "reference_class_count": len(self.classes), "correct_class_count": len(self.correct_classes),
            "reference_classes": sorted(self.classes), "correctly_seen_classes": sorted(self.correct_classes),
            "metres": {k: {"reference": c["ref_" + k], "compared": len(v),
                           "mae_m": sum(v) / len(v) if v else None} for k, v in self.errors_m.items()},
        }


def _score_printed(scores, case, label, expected, actual, evidence):
    for name, value in expected.items():
        if value is None:
            continue
        got = actual.get(name)
        reference = _digits(value)
        edits = _distance(reference, _digits(got))
        scores.counts.update(chars=len(reference), edits=edits)
        if name == "ore_captions":
            gold_rows = Counter(_digits(v) for v in value)
            seen = Counter(_digits(v) for v in got or [])
            scores.detection("captions", len(value), len(got or []), (gold_rows & seen).total())
        if edits:
            scores.diff(case, label, "printed." + name, value, got, evidence)


def _score_metres(scores, name, expected, observed):
    if expected is None:
        return None
    scores.counts["ref_" + name] += 1
    errors = scores.errors_m[name]
    if observed is None:
        return None
    error = abs(_value(expected) - _value(observed))
    errors.append(error)
    return error


def _rock(value):
    return canonical(" ".join(value) if isinstance(value, list) else value or "")


def _score_rock(scores, case, label, expected, actual):
    field_name = "lithology_ids" if expected.get("lithology_ids") else "lithology"
    if not expected.get(field_name):
        return
    name = _rock(expected[field_name])
    scores.classes.add(name)
    scores.counts["rock_ref"] += 1
    if name == _rock(actual.get(field_name)):
        scores.counts["rock_correct"] += 1
        scores.correct_classes.add(name)
    elif actual:
        scores.diff(case, label, field_name, expected[field_name], actual.get(field_name), actual.get("evidence"))


def _by_top(item):
    top = _value(item.get("top_depth_m"))
    return top if top is not None else float("inf")


def _score_intervals(scores, case, label, group, reference, actual, tolerance):
    if reference.get(group) is None:
        return
    expected, predicted = reference[group], actual.get(group) or []
    is_ore = group == "ore_crossings"
    if is_ore:
        if "ore_bands" in reference:
            predicted = [p for p in predicted if p.get("band") in reference["ore_bands"]]
        expected, predicted = sorted(expected, key=_by_top), sorted(predicted, key=_by_top)
    fields = ("top_depth_m", "bottom_depth_m") if is_ore else ("base_elevation_m",)
    matches = dict(_match_intervals(expected, predicted, fields, tolerance))
    scores.detection("ore" if is_ore else "layers", len(expected), len(predicted), len(matches))
    correct_band = 0
    for i, item in enumerate(expected):
        found = predicted[matches[i]] if i in matches else {}
        if not found:
            scores.diff(case, label, f"{group}[{i}]", item, None)
        for key in fields:
            _score_metres(scores, key, item.get(key), found.get(key))
        if is_ore and item.get("band") is not None:
            if found.get("band") == item["band"]:
                correct_band += 1
            elif found:
                scores.diff(case, label, "ore.band", item["band"], found.get("band"), found.get("evidence"))
        elif not is_ore:
            _score_rock(scores, case, label, item, found)
    if is_ore and all(item.get("band") for item in expected):
        scores.detection("ore_band", len(expected), len(predicted), correct_band)
    used = set(matches.values())
    for i, extra in enumerate(predicted):
        if i not in used:
            scores.diff(case, label, group, None, extra, extra.get("evidence"))


def score_case(scores: Scores, case: str, gold: dict, rows: list[dict], tolerance: float):
    by_well = defaultdict(deque)
    for row in rows:
        by_well[(row["section"], str(row["number"]).strip())].append(row)
    matched = 0
    for ref in gold["rows"]:
        well = str(ref["number"]).strip()
        key = (ref.get("section", 1), well)
        actual = by_well[key].popleft() if by_well[key] else {}
        label = f"{key[0]}/{well}"
        if actual:
            matched += 1
        else:
            scores.diff(case, label, "well", well, None)
        for name in ("collar_elevation_m", "water_elevation_m", "total_depth_m"):
            error = _score_metres(scores, name, ref.get(name), actual.get(name))
            if ref.get(name) is not None and (error is None or error > tolerance):
                scores.diff(case, label, name, ref[name], actual.get(name), actual.get("evidence"))
        _score_printed(scores, case, label, ref.get("printed") or {}, actual.get("printed") or {},
                       actual.get("evidence"))
        for group in ("layers", "ore_crossings"):
            _score_intervals(scores, case, label, group, ref, actual, tolerance)
    complete = gold.get("wells_complete", True)
    scores.wells_fully_labeled &= complete
    scores.detection("wells", len(gold["rows"]), len(rows) if complete else matched, matched)
    if complete:
        # Extra transcripts count as insertions only for fields annotated throughout the sheet.
        fields = [{k for k, v in (r.get("printed") or {}).items() if v is not None} for r in gold["rows"]]
        covered = set.intersection(*fields) if fields else set()
        for remaining in by_well.values():
            for extra in remaining:
                scores.diff(case, extra.get("number"), "well", None, extra.get("number"), extra.get("evidence"))
                empty = {k: [] if k == "ore_captions" else "" for k in covered}
                _score_printed(scores, case, extra.get("number"), empty, extra.get("printed") or {},
                               extra.get("evidence"))
