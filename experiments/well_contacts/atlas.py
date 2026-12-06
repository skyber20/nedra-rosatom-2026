"""Extract original legend glyph pixels; never infer contacts from the legend."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader

from well_processor.source import rgb_pixels

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def build_atlas(output, spec_path=Path(__file__).with_name("atlas_spec.json")):
    spec = json.loads(Path(spec_path).read_text())
    source = ROOT / spec["source_pdf"]
    page = PdfReader(source).pages[spec["page"] - 1]
    embedded = page.images[spec["image_index"]]
    original = embedded.image
    original, warnings = rgb_pixels(original, original.info.get("icc_profile"))
    if list(original.size) != spec["expected_size_px"]:
        raise ValueError("Source raster changed: review glyph coordinates")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    items = []
    sheet = Image.new("RGB", (600, 160 * ((len(spec["glyphs"]) + 3) // 4)), "#f3f5f7")
    draw = ImageDraw.Draw(sheet)
    for i, glyph in enumerate(spec["glyphs"]):
        crop = original.crop(tuple(glyph["bbox"]))
        name = glyph["id"] + ".png"
        crop.save(output / name)
        # White paper becomes transparent ink during compositing, but the atlas
        # itself preserves the original RGB crop exactly.
        if float((np.asarray(crop).max(2) < 150).mean()) < .003:
            raise ValueError("Empty glyph crop: " + glyph["id"])
        items.append(dict(glyph, image=name, sha256=sha256(output / name)))
        x, y = (i % 4) * 150, (i // 4) * 160
        sheet.paste(crop, (x + (150-crop.width)//2, y + 30))
        draw.text((x + 8, y + 110), glyph["id"], fill="#142337")
    sheet.save(output / "overview.png")
    manifest = dict(spec, glyphs=items, source_sha256=sha256(source),
                    embedded_image_name=embedded.name, warnings=warnings,
                    spec_sha256=sha256(spec_path), extractor_sha256=sha256(__file__),
                    use="Shared declared style reference; real evaluation must use other source documents")
    write_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_atlas(args.output)
    print(json.dumps({"glyphs": len(result["glyphs"]), "output": str(args.output)}))
