"""Verify an exported worksheet against saved well geometry and the folder's canonical ID dictionary."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from openpyxl import load_workbook


LEGENDS = Path(__file__).resolve().parents[2] / "well_processor/develop_assets/legends"
CATALOG = {1: "folder1-page9.json", 2: "folder2-page24.json", 3: "folder3-page1.json"}
NUMBER, COLLAR, WATER = "Номер скважины", "Абсолютная отметка устья", "Абсолютная отметка уровня подземных вод"
BOTTOM, ROCK = "Абсолютная отметка подошвы слоя ", "Описание слоя "


def load_records(run):
    photo = json.loads((run / "source.json").read_bytes())
    raw = (run / "request/request.json").read_bytes()
    request = json.loads(raw)
    answers = json.loads((run / "labels.json").read_bytes())
    if sha256(raw).hexdigest() != photo["request_sha256"] or answers["request_sha256"] != photo["request_sha256"]:
        raise ValueError("Исходные вычисления и ответы относятся к разным прогонам")
    catalog = (LEGENDS / CATALOG[photo["folder"]]).read_bytes()
    if sha256(catalog).hexdigest() != request["legend"]["catalog_sha256"]:
        raise ValueError("Для сверки необходима версия справочника, использованная в прогоне")
    names = {e["code"]: e["name"] for e in json.loads(catalog)["legend"]}
    labels = {row["interval_id"]: row["code"] for row in answers["labels"]}
    ids = [i["id"] for w in request["wells"] for i in w["intervals"]]
    if set(labels) != set(ids) or len(labels) != len(answers["labels"]) or len(set(ids)) != len(ids):
        raise ValueError("В сохранённых ответах пропущены, добавлены или продублированы интервалы")
    if set(labels.values()) - set(names) - {None}:
        raise ValueError("В сохранённых ответах есть код вне справочника папки")
    return photo, request, labels, names


def same(actual, expected):
    if isinstance(expected, (int, float)):
        return type(actual) in (int, float) and isclose(actual, expected, rel_tol=0, abs_tol=1e-6)
    return actual == expected


def check_workbook(book, run):
    photo, request, labels, names = load_records(Path(run))
    parts = {p["id"]: p for p in request["parts"]}
    wells = defaultdict(list)
    for well in request["wells"]:
        part = parts[well["part_id"]]
        wells[part["section_id"], part["part"], well["number"] or ""].append(well)
    errors = []
    summary = {"photo": photo["id"], "wells": len(request["wells"]), "intervals": len(labels),
               "named": sum(code is not None for code in labels.values()),
               "unknown_types": sum(code is None for code in labels.values()),
               "unresolved_wells_in_geometry": len(request.get("unresolved_wells", [])), "errors": errors}
    wb = load_workbook(book, read_only=True, data_only=True)
    try:
        if len(wb.worksheets) != 1:
            errors.append({"issue": "sheet_count", "expected": 1, "actual": len(wb.worksheets)})
            return summary
        rows = iter(wb.worksheets[0].values)
        head = next(rows, ())
        official = [NUMBER, COLLAR, WATER]
        for n in range(1, 19):
            official.extend((BOTTOM + str(n), ROCK + str(n)))
        official.extend(("Урановые оруднения с бортовым содержанием 0.01% и более", None))
        if tuple(official) != head[:len(official)]:
            errors.append({"issue": "template_header_order"})
        required = {NUMBER, COLLAR, WATER, "ID фото", "Разрез", "Часть", "Найдено интервалов", "Типов определено"}
        expected_max = max(18, max((len(w["intervals"]) for w in request["wells"]), default=0))
        for n in range(1, expected_max + 1):
            required.update((BOTTOM + str(n), ROCK + str(n)))
        counts = Counter(head)
        unexpected = [h for h in counts if isinstance(h, str) and h.startswith((BOTTOM, ROCK)) and h not in required]
        if unexpected:
            errors.append({"issue": "unexpected_layer_columns", "columns": unexpected})
        bad = sorted(h for h in required if counts[h] != 1)
        if bad:
            errors.append({"issue": "missing_or_duplicate_headers", "columns": bad})
            return summary
        seen = Counter()
        for row_number, values in enumerate(rows, 2):
            if not any(v is not None for v in values):
                continue
            row = dict(zip(head, values))
            number = str(row[NUMBER]) if row[NUMBER] is not None else ""
            key = row["Разрез"], row["Часть"], number
            seen[key] += 1

            def compare(field, expected):
                if not same(row[field], expected):
                    errors.append({"issue": "value", "row": row_number, "well": number, "field": field,
                                   "expected": expected, "actual": row[field]})

            compare("ID фото", photo["id"])
            placeholder = not wells and key == (None, None, "")
            if placeholder:
                well = {"collar": {}, "intervals": []}
            else:
                matches = wells.get(key, [])
                if seen[key] != 1 or len(matches) != 1:
                    errors.append({"issue": "unexpected_or_ambiguous_well", "row": row_number, "key": key})
                    continue
                well = matches[0]
            compare(COLLAR, well["collar"].get("elevation_m"))
            compare(WATER, well.get("water_m"))
            intervals = well["intervals"]
            compare("Найдено интервалов", len(intervals))
            compare("Типов определено", sum(labels[i["id"]] is not None for i in intervals))
            previous = row[COLLAR]
            for n in range(1, expected_max + 1):
                height, name = BOTTOM + str(n), ROCK + str(n)
                expected_z = expected_name = None
                if n <= len(intervals):
                    item = intervals[n - 1]
                    expected_z, code = item["bottom"]["elevation_m"], labels[item["id"]]
                    expected_name = names[code] if code is not None else None
                compare(height, expected_z)
                compare(name, expected_name)
                z = row[height]
                if type(z) in (int, float) and isfinite(z):
                    if type(previous) in (int, float) and z >= previous:
                        errors.append({"issue": "bottom_not_below_previous", "row": row_number, "well": number, "layer": n})
                    previous = z
        for key, group in wells.items():
            if seen[key] != len(group):
                errors.append({"issue": "well_count", "key": key, "expected": len(group), "actual": seen[key]})
        if not wells and seen != Counter({(None, None, ""): 1}):
            errors.append({"issue": "empty_sheet_metadata_row"})
    finally:
        wb.close()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сверить записанные скважины, подошвы и названия с сохранённым прогоном.")
    parser.add_argument("workbook", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = check_workbook(args.workbook, args.run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(bool(result["errors"]))
