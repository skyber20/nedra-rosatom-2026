"""Freeze reviewed native crops, their independent labels and the ID-to-name catalog locally."""

import argparse
import json
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image

from geovlm.extraction.images import ImageSources, Source
from ..catalogue import crop_png
from ..run import write_json
from .client import PROMPT, choice_type


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prepare(directory, spec_file, native_catalogue, montages):
    start = perf_counter()
    spec = read(spec_file)
    if len(spec["cases"]) != 10 or len({c["id"] for c in spec["cases"]}) != 10:
        raise ValueError("Ten distinct intervals are required")
    old = read(montages / "registration.json")
    qa = read(montages / "visual-qa.json")
    if not qa["approved"] or digest((montages / "registration.json").read_bytes()) != qa["registration_sha256"]:
        raise ValueError("Original legend montage QA does not match")
    if digest(native_catalogue.read_bytes()) != old["baseline_sha256"]:
        raise ValueError("Original ID catalogue differs")
    catalogues = read(native_catalogue)["catalogues"]
    cases = []
    legends = {}
    for family in dict.fromkeys(c["family"] for c in spec["cases"]):
        registration = old["catalogues"][family]
        filename = registration["file"]
        png = (montages / filename).read_bytes()
        if digest(png) != registration["sha256"]:
            raise ValueError("Reviewed montage changed")
        samples = {s["id"]: {"name": s["name"], "base": s["base"]} for s in catalogues[family]["samples"]}
        if set(samples) != set(registration["placements"]):
            raise ValueError("Printed IDs and lookup table differ")
        with (directory / filename).open("xb") as out:
            out.write(png)
        legends[family] = {"asset": filename, "sha256": digest(png), "samples": samples,
                           "schema": choice_type(samples).model_json_schema()}
    legend_s = perf_counter() - start
    with ExitStack() as stack:
        reader = ImageSources(stack)
        images = {}
        page_read_s = {}
        for case in spec["cases"]:
            page_id = (case["family"], case["page"])
            if page_id not in images:
                page_start = perf_counter()
                source = Source(Path(spec["pdfs"][case["family"]]), case["page"], 1)
                raw = reader.read(source)
                image = stack.enter_context(Image.open(BytesIO(raw.data)))
                image.load()
                images[page_id] = image
                page_read_s["%s/p%s" % page_id] = perf_counter() - page_start
            crop_start = perf_counter()
            png = crop_png(images[page_id], case["box"])
            if digest(png) != case["visually_reviewed_sha256"]:
                raise ValueError(f"PDF extraction differs from the visually reviewed target {case['id']}")
            with (directory / case["asset"]).open("xb") as out:
                out.write(png)
            samples = legends[case["family"]]["samples"]
            if any(sample not in samples for sample in case["exact_ids"] + case["compatible_ids"]):
                raise ValueError("Unknown ID in visual reference")
            cases.append({**case, "sha256": digest(png), "crop_s": perf_counter()-crop_start})
    registration = {"prompt": PROMPT, "reference": spec["reference"], "pdfs": spec["pdfs"],
                    "selection_sha256": spec["selection_sha256"], "catalogues": legends, "cases": cases}
    path = directory / "registration.json"
    write_json(path, registration)
    with (directory / "registration.sha256").open("x") as out:
        out.write(digest(path.read_bytes()) + "  registration.json\n")
    write_json(directory / "preparation.json", {"total_s": perf_counter()-start, "cached_montages_s": legend_s,
               "pdf_pages_s": page_read_s, "sum_crop_s": sum(c["crop_s"] for c in cases)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("directory", "spec", "catalogue", "montages"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.directory, args.spec, args.catalogue, args.montages)
