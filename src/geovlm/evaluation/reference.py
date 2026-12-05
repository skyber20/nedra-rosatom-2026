import re
import unicodedata
from pathlib import Path

from openpyxl import load_workbook

from geovlm.storage import read_json


def canonical(value) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().replace("ё", "е").split())


def _xlsx(path: Path) -> dict:
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.values
        headings = [canonical(v) if v is not None else "" for v in next(rows, ())]
        try:
            id_col = headings.index("номер скважины")
        except ValueError:
            raise ValueError(f"{path.name}: в первой строке нет столбца «Номер скважины»") from None
        scalars = {"абсолютная отметка устья": "collar_elevation_m",
                   "абсолютная отметка уровня подземных вод": "water_elevation_m"}
        pairs = {}
        ore = []
        for i, header in enumerate(headings):
            layer = re.fullmatch(r"(абсолютная отметка подошвы слоя|описание слоя)\s*(\d+)", header)
            if layer:
                field = "lithology" if layer[1] == "описание слоя" else "base_elevation_m"
                pairs.setdefault(int(layer[2]), {})[field] = i
            if "орудн" in header and re.search(r"0[.,]01", header):
                if "более" in header or "не менее" in header or "≥" in header:
                    ore.append((i, ">=0.01%"))
                elif "менее" in header or "<" in header:
                    ore.append((i, "<0.01%"))
        result = []
        for values in rows:
            if values[id_col] is None:
                continue
            row = {"section": 1, "number": str(values[id_col]).strip()}
            for i, header in enumerate(headings):
                if header in scalars and values[i] is not None:
                    row[scalars[header]] = values[i]
            layers = []
            for _, columns in sorted(pairs.items()):
                entry = {k: values[j] for k, j in columns.items() if values[j] is not None}
                if entry:
                    layers.append(entry)
            if layers:
                row["layers"] = layers
            crossings = []
            for i, band in ore:
                top, bottom = values[i], values[i + 1] if i + 1 < len(values) else None
                if top is not None or bottom is not None:
                    interval = {"band": band}
                    if top is not None:
                        interval["top_depth_m"] = top
                    if bottom is not None:
                        interval["bottom_depth_m"] = bottom
                    crossings.append(interval)
            if crossings:
                row["ore_crossings"] = crossings
                row["ore_bands"] = sorted({x["band"] for x in crossings})
            result.append(row)
        return {"wells_complete": True, "rows": result}
    finally:
        book.close()


def load_reference(path: Path) -> dict:
    if path.suffix.lower() == ".xlsx":
        return _xlsx(path)
    if path.suffix.lower() != ".json":
        raise ValueError("Эталон должен быть .xlsx или .json")
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError(f"{path.name}: ожидается объект с массивом rows")
    if type(data.get("wells_complete", True)) is not bool:
        raise ValueError(f"{path.name}: wells_complete должно быть true или false")
    for row in data["rows"]:
        if not isinstance(row, dict) or row.get("number") is None:
            raise ValueError(f"{path.name}: каждая эталонная строка должна содержать number")
        if type(row.get("section", 1)) is not int or row.get("section", 1) < 1:
            raise ValueError(f"{path.name}: section должно быть целым числом начиная с 1")
        for field in ("layers", "ore_crossings"):
            items = row.get(field)
            if items is not None and (not isinstance(items, list) or not all(isinstance(v, dict) for v in items)):
                raise ValueError(f"{path.name}: {field} должно быть массивом объектов")
    return data
