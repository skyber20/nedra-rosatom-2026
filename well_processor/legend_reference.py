"""Эталонные литологии и растровые образцы, привязанные к источнику легенды."""

from pathlib import Path
from functools import lru_cache
from hashlib import sha256 as bytes_hash
from io import BytesIO
import json
import shutil
import tempfile

from .records import read_json, sha256


CATALOG_SCHEMA = "nedra/legend-catalog-v1"
DEFAULT_CATALOG = Path(__file__).with_name("develop_assets") / "legends" / "folder1-page9.json"
FOLDER1_SHA256 = "48d31465e85f16b054a333c34145642100e926de5f00e4badd052c90d9e0585f"
# Earlier requests may contain the original montage with the same IDs and names.
FOLDER1_ORIGINAL_SWATCH = "b447f179bc89ec401b2e2bf3502652269ec747a224eb227c371cb5c7c99dd80e"
FOLDER1_CAPTIONED_SWATCH = "7310e7c231c01f1d8ad845b26050603d2f0623b84b249d67566e6cd947742824"
FOLDER1_CAPTIONED_CATALOG = "48bace10440097c6d9f36d2e462236a2024e43d9e7b6d04982d5bf9abb8990a9"
FOLDER2_SHA256 = "6ef72442aa609e235017a84c7201bd4e983f2bba39ef9091238adcbb3f661add"
FOLDER3_SHA256 = "ee0d84d50a2cb3ed764cdf05765198dd5f56ebc4461fe1073039422d55fba509"
SOURCE_FOLDERS = {FOLDER1_SHA256: 1, FOLDER2_SHA256: 2, FOLDER3_SHA256: 3}
FIRST_LEGEND = (FOLDER1_SHA256, 9)

# Fingerprints verify historical, self-contained requests without shipping their catalogs.
# Each pair authenticates (code, name, pattern) rows and the original swatch PNG.
ARCHIVED_LEGENDS = {
    (FOLDER2_SHA256, 24): ("cb30410d0dc479e70015ccba001e233a34afa9d570482b87b7f68e109959ed05",
                           "06e654af0194f4124c8b01c2e588cbf78599848b25bb4d954143534b5c379564"),
    (FOLDER3_SHA256, 1): ("7c93445a5acf8df2e4bb56ca0e464d01b3634a8b960ceaa3bb13e629c17349f3",
                          "fba17ca5f1294e56e549d6d8966e1c530aa3811e1dfedb8a5306550bbaef0da7"),
}
ARCHIVED_UNION = ("565dd370bfdecef3c7162e387f3d1c505952b462e8b335653d3344b65cd925f0",
                  "77a7f26e43dfa1e2e3e8af3f647339bf1f221a77489d200140af5b0e8288dad4",
                  "5805026be575ff9ee0d75252f6598f855bfafa08ee71f36b45f89c6759425c67")


class UnsupportedLegendLayout(ValueError):
    """A valid project legend without a known layout for its ID cards."""


def is_card_layout(portal, digest):
    source = (portal.get("source_sha256"), portal.get("page"))
    if source == FIRST_LEGEND:
        return digest in (read_json(DEFAULT_CATALOG)["swatches"]["sha256"], FOLDER1_CAPTIONED_SWATCH)
    return source in ARCHIVED_LEGENDS and digest == ARCHIVED_LEGENDS[source][1]


def compact_swatch_png(portal, card_count, png, digest):
    """Retain the ID and every hatch pixel of each verified card."""
    from PIL import Image

    if portal.get("kind") == "combined-id-atlas":
        return png
    if not is_card_layout(portal, digest):
        raise UnsupportedLegendLayout("Неизвестная компоновка коллажа")
    rows = (card_count + 3) // 4
    with Image.open(BytesIO(png)) as source:
        if source.size == (1088, 105 * rows):
            return png
        if source.size != (1088, 167 * rows):
            raise ValueError("Изменился формат ячеек коллажа")
        board = Image.new("RGB", (source.width, 105 * rows), "white")
        for row in range(rows):
            top = 167 * row
            board.paste(source.crop((0, top, source.width, top + 105)), (0, 105 * row))
    data = BytesIO()
    board.save(data, format="PNG")
    return data.getvalue()


def known_series(source_hash, raster_hash):
    if source_hash in SOURCE_FOLDERS:
        return SOURCE_FOLDERS[source_hash]
    index = DEFAULT_CATALOG.with_name("source-rasters.json")
    return _raster_series(index).get(raster_hash, 0)


@lru_cache(maxsize=1)
def _raster_series(index):
    return read_json(index)


def legend_codes(entries):
    if not isinstance(entries, list):
        raise ValueError("В легенде нужен список литологических позиций")
    codes = set()
    for entry in entries:
        code = entry.get("code") if isinstance(entry, dict) else None
        if not isinstance(code, str) or not code.strip() or code in codes:
            raise ValueError("Коды литологий должны быть непустыми и уникальными")
        if any(not isinstance(entry.get(key), str) or not entry[key].strip() for key in ("name", "pattern")):
            raise ValueError(f"Запись {code} должна содержать название и описание печатного знака")
        codes.add(code)
    return codes


def uses_first_catalog(portal):
    return ((portal.get("source_sha256"), portal.get("page")) == FIRST_LEGEND
            and portal.get("catalog_sha256") in (sha256(DEFAULT_CATALOG), FOLDER1_CAPTIONED_CATALOG))


def check_catalog_entries(entries, expected):
    """Allow reordering, but bind every code to both its printed name and its sign."""
    legend_codes(entries)

    def by_code(rows):
        return {row["code"]: (row["name"], row["pattern"]) for row in rows}

    if by_code(entries) != by_code(expected):
        raise ValueError("Коды, названия и знаки должны точно совпадать со справочником исходной легенды")


def read_catalog(path):
    path = Path(path)
    record = read_json(path)
    if record.get("schema") != CATALOG_SCHEMA:
        raise ValueError("Неизвестный формат справочника легенды")
    source = record.get("source", {})
    if not source.get("file") or type(source.get("page")) is not int or source["page"] < 1:
        raise ValueError("Укажите имя файла и страницу исходной легенды")
    if not legend_codes(record.get("legend")):
        raise ValueError("Справочник легенды должен содержать литологические позиции")
    swatches = record.get("swatches")
    if swatches is not None:
        name = swatches.get("image", "")
        reference = record.get("reference_image_sha256")
        if (not name or Path(name).name != name or Path(name).suffix.lower() != ".png"
                or not reference or swatches.get("reference_image_sha256") != reference):
            raise ValueError("Укажите PNG образцов и хеш исходного изображения этой легенды")
        if swatches.get("sha256") != sha256(path.parent / name):
            raise ValueError("Растровые образцы изменились после подготовки справочника")
    return record


def _swatch_profiles(image, boxes, native_boxes, pitch, provenance):
    from .hatching import METHOD, observe, summarize

    profiles = {}
    for code, box in boxes.items():
        source = native_boxes.get(code)
        if (not source or len(source) != 4 or len(box) != 4
                or not all(type(v) is int for v in (*box,*source)) or min(source[:2]) < 0):
            raise ValueError(f"Не задан прямоугольник исходного образца {code}")
        x, y, r, b = box
        if (not (0 <= x < r <= image.width and 0 <= y < b <= image.height)
                or (r-x, b-y) != (source[2]-source[0], source[3]-source[1])):
            raise ValueError(f"Нужен образец {code} в масштабе исходного растра 1:1")
        with image.crop(box) as sample:
            profiles[code] = dict(summarize([observe(sample, source[:2], pitch)]), source_box_px=source)
    return {"method": METHOD, "location_source": provenance, "paper_pixel_pitch_mm": pitch, "codes": profiles}


def catalog_hatching(portal, swatch):
    from PIL import Image

    if swatch is None:
        return None
    if portal.get("source_sha256") == FOLDER1_SHA256 and portal.get("page") == 9:
        catalog = read_catalog(DEFAULT_CATALOG)
        geometry = read_json(DEFAULT_CATALOG.with_name("folder1-page9-hatching.json"))
        specs = catalog["swatches"]
        if (geometry["swatches_sha256"] != specs["sha256"]
                or geometry["reference_image_sha256"] != catalog["reference_image_sha256"]):
            raise ValueError("Геометрия штриховки относится к другой легенде")
        specs = dict(specs, boxes_in_image_px=geometry["boxes_in_image_px"])
        raster = geometry["source_raster"]
        # The archived page-nine layouts contain the same registered native swatches.
        if swatch[1] != specs["sha256"]:
            if swatch[1] not in (FOLDER1_CAPTIONED_SWATCH, FOLDER1_ORIGINAL_SWATCH) or sha256(swatch[0]) != swatch[1]:
                raise ValueError("Образцы страницы 9 не соответствуют паспорту")
            swatch = DEFAULT_CATALOG.parent / specs["image"], specs["sha256"]
    else:
        specs, raster = portal["swatches"], portal.get("source_raster", {})
    boxes = specs.get("boxes_in_image_px")
    if not boxes:
        return None
    if portal.get("entries") and not set(boxes) <= legend_codes(portal["entries"]):
        raise ValueError("Код образца отсутствует в выбранной легенде")
    native_boxes = specs.get("boxes_in_reference_px", {})
    size = raster.get("size_px")
    if size and any(len(b) != 4 or b[2] > size[0] or b[3] > size[1] for b in native_boxes.values()):
        raise ValueError("Образец выходит за границы исходного растра легенды")
    path, digest = swatch
    if digest != specs["sha256"] or sha256(path) != digest:
        raise ValueError("Изображение образцов легенды изменилось")
    with Image.open(path) as atlas:
        result = _swatch_profiles(atlas, boxes, native_boxes, raster.get("pixel_pitch_mm"),
                                  "registered_native_crops")
    return dict(result, image_sha256=digest, source_raster=raster)


def located_hatching(root, portal, entries):
    """A model may locate swatches. All dimensions are measured on the original page raster."""
    from PIL import Image

    native = portal.get("native_raster")
    if not native:
        return None
    path = root / native["image"]
    if sha256(path) != native["sha256"]:
        raise ValueError("Исходный растр легенды изменился")
    with Image.open(path) as image:
        boxes = {}
        for entry in entries:
            box = entry.get("sample_box_1000")
            if not isinstance(box, list) or len(box) != 4 or not all(type(v) is int and 0 <= v <= 1000 for v in box):
                continue
            x, y, r, b = [round(k*d/1000) for k,d in zip(box, image.size*2)]
            if min(r-x,b-y) >= 6 and (r-x)*(b-y) < image.width*image.height*.08:
                boxes[entry["code"]] = [x,y,r,b]
        # Overlapping interiors give ambiguous ownership of the printed sign.
        def overlaps(a, b):
            return min(a[2],b[2]) > max(a[0],b[0]) and min(a[3],b[3]) > max(a[1],b[1])
        unique = {k:v for k,v in boxes.items() if not any(overlaps(v, w) for j,w in boxes.items() if j != k)}
        result = _swatch_profiles(image, unique, unique, native.get("pixel_pitch_mm"), "vlm_proposed_interiors")
    return dict(result, image_sha256=native["sha256"])


def prepare_legend(root, document=None, page=None, catalog_path=None):
    if catalog_path is not None and (document is not None or page is not None):
        raise ValueError("Укажите готовый справочник или файл и страницу легенды")
    if (document is None) != (page is None):
        raise ValueError("Для отдельной легенды укажите документ и номер страницы")
    if document is not None:
        digest = sha256(document)
        if (digest, page) != FIRST_LEGEND:
            from PIL import Image
            from .source import load_source

            with tempfile.TemporaryDirectory() as directory:
                sheet = load_source(document, page, Path(directory))
                with sheet.image as image:
                    native = root / "legend-native.png"
                    image.save(native)
                    raster = {"image": native.name, "sha256": sha256(native), "size_px": list(image.size),
                              **{k:sheet.info.get(k) for k in ("pixel_pitch_mm", "method", "pdf_image", "pdf_placement_pt")}}
                    image.thumbnail((3600, 3600), Image.Resampling.LANCZOS)
                    image.save(root / "legend.png")
            return {"file": Path(document).name, "page": page, "source_sha256": digest,
                    "image": "legend.png", "sha256": sha256(root / "legend.png"), "native_raster": raster}
    path = Path(catalog_path) if catalog_path is not None else DEFAULT_CATALOG
    catalog = read_catalog(path)
    data = {**catalog["source"], "entries": catalog["legend"],
            "catalog_sha256": sha256(path), "producer": catalog.get("producer")}
    swatches = catalog.get("swatches")
    if swatches is not None:
        target = root / "legend-swatches.png"
        shutil.copyfile(path.parent / swatches["image"], target)
        data["swatches"] = {**swatches, "image": target.name}
        if "source_raster" in catalog:
            data["source_raster"] = catalog["source_raster"]
        profiles = catalog_hatching(data, (target, swatches["sha256"]))
        if profiles is not None:
            data["hatch_measurements"] = profiles
    return data


def request_reference(root, portal):
    """Resolve the codebook even for an older request containing just an image of page 9."""
    entries = portal.get("entries")
    swatches = portal.get("swatches")
    source = (portal.get("source_sha256"), portal.get("page"))
    if portal.get("kind") == "combined-id-atlas" or (source in ARCHIVED_LEGENDS and entries is not None):
        legend_codes(entries)
        def signature(value):
            return bytes_hash(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        rows = sorted((r["code"], r["name"], r["pattern"]) for r in entries)
        if portal.get("kind") == "combined-id-atlas":
            expected_rows, expected_aliases, expected_png = ARCHIVED_UNION
            if signature(portal.get("aliases")) != expected_aliases:
                raise ValueError("Соответствие кодов в архивном запросе изменилось")
        else:
            expected_rows, expected_png = ARCHIVED_LEGENDS[source]
        filename = (swatches or {}).get("image")
        if (signature(rows) != expected_rows or not filename or Path(filename).name != filename
                or swatches.get("sha256") != expected_png or sha256(root / filename) != expected_png):
            raise ValueError("Образцы не соответствуют справочнику сохранённого прогона")
        return entries, (root / filename, expected_png)
    if source == FIRST_LEGEND:
        catalog = read_catalog(DEFAULT_CATALOG)
        if entries is not None:
            check_catalog_entries(entries, catalog["legend"])
        entries = catalog["legend"]
        expected = catalog["swatches"]
        if swatches is None:
            root, swatches = DEFAULT_CATALOG.parent, expected
        elif swatches.get("sha256") not in (expected["sha256"], FOLDER1_CAPTIONED_SWATCH, FOLDER1_ORIGINAL_SWATCH):
            raise ValueError("Образцы не соответствуют странице исходной легенды")
    if entries is not None:
        legend_codes(entries)
    image = None if swatches is None else (root / swatches["image"], swatches["sha256"])
    return entries, image
