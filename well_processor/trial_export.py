"""Produce one template-shaped worksheet and record stage deadlines using monotonic clocks."""

import argparse
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from zipfile import ZipFile
from .develop import _node
from .legend_vlm import validate_result
from .records import read_json, sha256, write_json
from .trial import replay


def timed_ore(root):
    """Read ore annotations from the finished geometry, independently of rock labels."""
    from .ore_observations import measure

    start = time.perf_counter()
    request = read_json(root / "request/request.json")
    folder = read_json(root / "source.json")["folder"]
    assays = measure(root, request, folder)
    return assays, start, time.perf_counter()


def export(root, target, preview=None, *, node=None, artifact_modules=None, prepared_ore=None):
    root, target = map(Path, (root, target))
    review = root / "review"
    profile = read_json(root / "times.json")
    photo = read_json(root / "source.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    previous = profile.get("validate", 0) if (root / "labels.json").exists() else 0
    batch_record = review / "batches.json"
    cached = read_json(batch_record) if batch_record.exists() else {}
    detail_path = review / "full-height.json"
    detail_hash = sha256(detail_path) if detail_path.exists() else None
    live = bool(cached.get("provider"))
    if live and (cached["request_sha256"] != photo["request_sha256"] or cached["labels_sha256"] != sha256(root / "labels.json")):
        raise ValueError("Ответ сервиса относится к другой геометрии или был изменён")
    if not live and (
        not (root / "labels.json").exists()
        or cached.get("answers_sha256") != sha256(review / "answers.txt")
        or cached.get("full_height_sha256") != detail_hash
        or cached.get("request_sha256") != photo["request_sha256"]
    ):
        replay(root, photo["folder"])
    req = read_json(root / "request/request.json")
    from .validation import validate_geometry
    validate_geometry(req)
    labels = validate_result(root / "request", read_json(root / "labels.json"))
    profile["validate"] = max(previous, time.perf_counter() - t)
    ore_file = root / "ore-observations.json"
    if prepared_ore is None and ore_file.exists() and "ore" in profile:
        assays = read_json(ore_file)
    else:
        if prepared_ore is None:
            assays, start, stop = timed_ore(root)
            seconds, overlap = stop - start, 0.0
        else:
            assays, seconds, overlap = prepared_ore
        profile["ore"] = seconds
        profile["ore_visual_overlap"] = overlap
        write_json(ore_file, assays)
    for w in req["wells"]:
        w["ore"] = assays.get(w["id"], [])
    profile["visual"] = cached["seconds"] if live else float((review / "stop").read_text()) - float(
        (review / "start").read_text()
    )
    initial_reader = root / "initial-modifiers" / "times.json"
    if initial_reader.exists():
        profile["visual_refinement"] = profile["visual"]
        profile["visual"] += read_json(initial_reader)["visual"]
    if detail_path.exists():
        profile["visual_full_height"] = read_json(detail_path)["seconds"]
        profile["visual"] += profile["visual_full_height"]
    extraction = read_json(root / "extraction/manifest.json")
    profile["ocr"] = extraction.get("ocr_timing", {}).get("seconds", 0)
    phases = [
        "source",
        "extract",
        "contacts",
        "panels",
        "boards",
        "visual",
        "validate",
        "ore",
    ]
    base = sum(profile.get(k, 0) for k in phases) - min(profile.get("ore_visual_overlap", 0), profile["visual"])
    table = [
        profile.get("source", 0),
        profile["ocr"],
        profile["extract"] - profile["ocr"],
        profile["contacts"],
        profile["panels"],
        profile.get("boards", 0),
        profile["visual"],
        profile["validate"],
    ]
    markers = [873173001, 873173002, 873173003]
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp)
        bundle = tmp / "input.json"
        out = tmp / "measured.xlsx"
        start = time.perf_counter()
        write_json(
            bundle,
            dict(
                request=req,
                labels=labels,
                photo=photo,
                reader=cached.get("provider"),
                seconds=table + markers,
                ore_seconds=profile["ore"],
            ),
        )
        args = SimpleNamespace(
            node=node or os.getenv("NEDRA_NODE"),
            artifact_modules=artifact_modules or os.getenv("NEDRA_ARTIFACT_MODULES"),
        )
        _node(args, ["single", bundle, out])
        profile["xlsx"] = time.perf_counter() - start
        profile["active_total"] = base + profile["xlsx"]
        profile["wall_to_xlsx"] = time.time() - profile["started"]
        # Record the observed first successful XLSX write, then stamp its measured
        # durations into ordinary numeric cells. Publish the completed ZIP atomically.
        final = tmp / "timed.xlsx"
        vals = [profile[k] for k in ("xlsx", "active_total", "wall_to_xlsx")]
        with ZipFile(out) as src, ZipFile(final, "w") as dst:
            for info in src.infolist():
                content = src.read(info)
                if info.filename == "xl/worksheets/sheet1.xml":
                    for marker, value in zip(markers, vals, strict=True):
                        old = f">{marker}<".encode()
                        assert old in content, marker
                        content = content.replace(old, f">{value:.6f}<".encode())
                dst.writestr(info, content)
        with ZipFile(final) as check:
            import xml.etree.ElementTree as ET
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            sheets = ET.fromstring(check.read("xl/workbook.xml")).findall("s:sheets/s:sheet", ns)
            sheet = ET.fromstring(check.read("xl/worksheets/sheet1.xml"))
            if len(sheets) != 1 or sheets[0].get("name") != "Sheet1" or sheet.findall(".//s:c[@t='e']", ns):
                raise ValueError("Excel не прошёл проверку единственного листа и значений ячеек")
        os.replace(final, target)
        profile["wall_to_publication"] = time.time() - profile["started"]
        write_json(root / "times.json", profile)
        if preview:
            write_json(
                bundle,
                dict(
                    request=req,
                    labels=labels,
                    photo=photo,
                    reader=cached.get("provider"),
                    seconds=table + vals,
                    ore_seconds=profile["ore"],
                ),
            )
            _node(args, ["single", bundle, out, Path(preview)])
    return profile


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--preview")
    a = p.parse_args()
    export(a.root, a.target, a.preview)
