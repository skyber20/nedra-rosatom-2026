"""Эталонные литологии и растровые образцы, привязанные к источнику легенды."""

from pathlib import Path
from functools import lru_cache
from hashlib import sha256 as bytes_hash
from io import BytesIO
import shutil
import tempfile

from .records import read_json, sha256


CATALOG_SCHEMA = "nedra/legend-catalog-v1"
DEFAULT_CATALOG = Path(__file__).with_name("develop_assets") / "legends" / "folder1-page9.json"
FOLDER1_SHA256 = "48d31465e85f16b054a333c34145642100e926de5f00e4badd052c90d9e0585f"
# Earlier requests may contain the original montage with the same IDs and names.
FOLDER1_ORIGINAL_SWATCH = "b447f179bc89ec401b2e2bf3502652269ec747a224eb227c371cb5c7c99dd80e"
SERIES_CATALOGS = {
    (FOLDER1_SHA256,9): DEFAULT_CATALOG,
    ("6ef72442aa609e235017a84c7201bd4e983f2bba39ef9091238adcbb3f661add",24): DEFAULT_CATALOG.with_name("folder2-page24.json"),
    ("ee0d84d50a2cb3ed764cdf05765198dd5f56ebc4461fe1073039422d55fba509",1): DEFAULT_CATALOG.with_name("folder3-page1.json"),
}


class UnsupportedLegendLayout(ValueError):
    """A valid project legend without a known layout for its ID cards."""


def compact_swatch_png(portal, card_count, png, digest):
    """Retain the ID and every hatch pixel of each verified card."""
    from PIL import Image

    if portal.get("kind") == "combined-id-atlas":
        return png
    catalog = SERIES_CATALOGS.get((portal.get("source_sha256"), portal.get("page")))
    if catalog is None or read_json(catalog)["swatches"]["sha256"] != digest:
        raise UnsupportedLegendLayout("Неизвестная компоновка коллажа")
    rows = (card_count + 3) // 4
    with Image.open(BytesIO(png)) as source:
        if source.size != (1088, 167 * rows):
            raise ValueError("Изменился формат ячеек коллажа")
        board = Image.new("RGB", (source.width, 105 * rows), "white")
        for row in range(rows):
            top = 167 * row
            board.paste(source.crop((0, top, source.width, top + 105)), (0, 105 * row))
    data = BytesIO()
    board.save(data, format="PNG")
    return data.getvalue()


def _catalog_manifest():
    return tuple((str(p), sha256(p), sha256(p.with_suffix(".png"))) for p in SERIES_CATALOGS.values())


@lru_cache(maxsize=2)
def _combined(manifest):
    """Keep literal printed names. The first matching entry supplies its original ID and swatch."""
    from PIL import Image

    entries, cards, aliases = {}, [], {}
    for path, _, _ in manifest:
        catalog = read_catalog(path)
        with Image.open(Path(path).with_name(catalog["swatches"]["image"])) as swatches:
            for index, row in enumerate(catalog["legend"]):
                if row["name"] not in entries:
                    entries[row["name"]] = dict(row)
                    x, y = index % 4 * 272, index // 4 * 167
                    cards.append(swatches.crop((x, y, x+272, y+105)).convert("RGB"))
                aliases[row["code"]] = entries[row["name"]]["code"]
    board = Image.new("RGB", (1088, 105*((len(cards)+3)//4)), "white")
    for index, card in enumerate(cards):
        board.paste(card, (index % 4 * 272, index // 4 * 105))
    data = BytesIO()
    board.save(data, format="PNG")
    return list(entries.values()), aliases, data.getvalue()


def prepare_combined(root):
    entries, aliases, data = _combined(_catalog_manifest())
    target = root / "legend-ids.png"
    target.write_bytes(data)
    return {"kind": "combined-id-atlas", "entries": entries, "aliases": aliases,
            "swatches": {"image": target.name, "sha256": bytes_hash(data).hexdigest()}}


def known_series(source_hash, raster_hash):
    for number, (digest, _) in enumerate(SERIES_CATALOGS, 1):
        if source_hash == digest:
            return number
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


def prepare_legend(root, document=None, page=None, catalog_path=None):
    if catalog_path is not None and (document is not None or page is not None):
        raise ValueError("Укажите готовый справочник или файл и страницу легенды")
    if (document is None) != (page is None):
        raise ValueError("Для отдельной легенды укажите документ и номер страницы")
    reference_path = DEFAULT_CATALOG
    if document is not None:
        digest = sha256(document)
        reference_path = SERIES_CATALOGS.get((digest, page))
        if reference_path is None:
            from PIL import Image
            from .source import load_source

            with tempfile.TemporaryDirectory() as directory:
                sheet = load_source(document, page, Path(directory))
                with sheet.image as image:
                    image.thumbnail((3600, 3600), Image.Resampling.LANCZOS)
                    image.save(root / "legend.png")
            return {"file": Path(document).name, "page": page, "source_sha256": digest,
                    "image": "legend.png", "sha256": sha256(root / "legend.png")}
    path = Path(catalog_path) if catalog_path is not None else reference_path
    catalog = read_catalog(path)
    data = {**catalog["source"], "entries": catalog["legend"],
            "catalog_sha256": sha256(path), "producer": catalog.get("producer")}
    swatches = catalog.get("swatches")
    if swatches is not None:
        target = root / "legend-swatches.png"
        shutil.copyfile(path.parent / swatches["image"], target)
        data["swatches"] = {**swatches, "image": target.name}
    return data


def request_reference(root, portal):
    """Resolve the codebook even for an older request containing just an image of page 9."""
    entries = portal.get("entries")
    swatches = portal.get("swatches")
    if portal.get("kind") == "combined-id-atlas":
        canonical, aliases, reference = _combined(_catalog_manifest())
        check_catalog_entries(entries, canonical)
        if (portal.get("aliases") != aliases or not swatches or swatches.get("image") != "legend-ids.png"
                or swatches.get("sha256") != bytes_hash(reference).hexdigest()
                or sha256(root / "legend-ids.png") != swatches["sha256"]):
            raise ValueError("Общий коллаж изменился относительно печатных справочников")
        return canonical, (root / "legend-ids.png", swatches["sha256"])
    known = SERIES_CATALOGS.get((portal.get("source_sha256"), portal.get("page")))
    if known is not None:
        catalog = read_catalog(known)
        if entries is not None:
            check_catalog_entries(entries, catalog["legend"])
        entries = catalog["legend"]
        expected = catalog["swatches"]
        if swatches is None:
            root, swatches = known.parent, expected
        elif swatches.get("sha256") != expected["sha256"] and not (
                known == DEFAULT_CATALOG and swatches.get("sha256") == FOLDER1_ORIGINAL_SWATCH):
            raise ValueError("Образцы не соответствуют странице исходной легенды")
    if entries is not None:
        legend_codes(entries)
    image = None if swatches is None else (root / swatches["image"], swatches["sha256"])
    return entries, image
