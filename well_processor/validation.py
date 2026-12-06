"""Structural and unit checks before publishing a workbook or a scene."""
from math import isfinite, isclose
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import xml.etree.ElementTree as ET


def finalize_xlsx(path):
    """Set calculation metadata and reject cached Excel errors without rewriting cell values."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ET.register_namespace("", ns)
    ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx") as temp, ZipFile(path) as source, ZipFile(temp.name, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename.startswith("xl/worksheets/sheet") and info.filename.endswith(".xml"):
                root = ET.fromstring(data)
                errors = [c.get("r") for c in root.iter(f"{{{ns}}}c") if c.get("t") == "e"]
                if errors:
                    raise ValueError(f"Ошибка Excel в {info.filename}: {', '.join(errors[:5])}")
            if info.filename == "xl/workbook.xml":
                root = ET.fromstring(data)
                calculation = root.find(f"{{{ns}}}calcPr")
                if calculation is None:
                    calculation = ET.SubElement(root, f"{{{ns}}}calcPr")
                calculation.attrib.update(calcMode="autoNoTable", iterate="1", iterateCount="100", iterateDelta="0.001")
                data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            target.writestr(info, data)
        target.close()
        path.write_bytes(Path(temp.name).read_bytes())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def validate_geometry(request):
    parts = {p["id"]: p for p in request["parts"]}
    if len(parts) != len(request["parts"]):
        raise ValueError("Повторные ID частей")
    seen_wells, seen_intervals = set(), set()
    for well in request["wells"]:
        if well["id"] in seen_wells or well["part_id"] not in parts:
            raise ValueError("Неверная привязка скважины к части")
        seen_wells.add(well["id"])
        box = parts[well["part_id"]]["source_bbox_px"]
        rate = well["vertical_metres_per_pixel"]
        if rate is not None and (not finite(rate) or rate <= 0):
            raise ValueError("Вертикальная калибровка должна быть положительной")
        collar = well["collar"]
        previous = collar["source_px"][1]
        for order, interval in enumerate(well["intervals"], 1):
            if (interval["id"] in seen_intervals or interval["well_key"] != well["id"]
                    or interval["part_id"] != well["part_id"] or interval["order"] != order):
                raise ValueError("Нарушена принадлежность или последовательность интервалов")
            seen_intervals.add(interval["id"])
            top, bottom = interval["top"], interval["bottom"]
            if not isclose(top["source_px"][1], previous, abs_tol=1e-6) or bottom["source_px"][1] <= previous:
                raise ValueError("Интервалы имеют пропуск, перекрытие или неположительную толщину")
            for point in (top, bottom):
                x, y = point["source_px"]
                if not all(map(finite, (x, y))) or not (box[0] <= x < box[2] and box[1] <= y < box[3]):
                    raise ValueError("Точка слоя вне исходной части")
                depth, z = point["depth_m"], point["elevation_m"]
                expected = (y-collar["source_px"][1])*rate if rate is not None else (0 if y == collar["source_px"][1] else None)
                if (depth is None) != (expected is None) or (depth is not None and not isclose(depth, expected, abs_tol=1e-6)):
                    raise ValueError("Глубина расходится с исходными пикселями и калибровкой")
                expected_z = collar["elevation_m"]-depth if collar["elevation_m"] is not None and depth is not None else None
                if (z is None) != (expected_z is None) or (z is not None and not isclose(z, expected_z, abs_tol=1e-6)):
                    raise ValueError("Абсолютная отметка расходится с устьем и глубиной")
            previous = bottom["source_px"][1]
        for ore in well.get("red_ore_intervals", []):
            if ore["source_bottom_px"][1] <= ore["source_top_px"][1]:
                raise ValueError("Неположительная толщина красного интервала")
            if (ore["from_m"] is None) != (ore["to_m"] is None):
                raise ValueError("Неполная калибровка красного интервала")
            if ore["from_m"] is not None and not (0 <= ore["from_m"] < ore["to_m"]):
                raise ValueError("Некорректная глубина красного интервала")
