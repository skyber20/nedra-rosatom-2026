"""Prepare the paired framed-legend variant for the unchanged Responses runner."""

import argparse
from copy import deepcopy
from io import BytesIO
from math import ceil
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageChops, ImageDraw, ImageFont

from ..run import write_json
from .prepare import digest, read
from .run import checked_asset


def frame_swatches(swatches, font):
    columns, margin, gap = 5, 24, 18
    max_width = max(im.width for im in swatches.values())
    max_height = max(im.height for im in swatches.values())
    width, height = max_width + 24, max_height + 56
    rows = ceil(len(swatches) / columns)
    sheet = Image.new("RGB", (2 * margin + columns * width + (columns - 1) * gap,
                              2 * margin + rows * height + (rows - 1) * gap), "white")
    pen = ImageDraw.Draw(sheet)
    positions = {}
    for i, (swatch_id, swatch) in enumerate(swatches.items()):
        x = margin + (i % columns) * (width + gap)
        y = margin + (i // columns) * (height + gap)
        pen.rounded_rectangle((x, y, x + width - 1, y + height - 1),
                              radius=8, outline="#CFD8E0", width=2)
        pen.rounded_rectangle((x + 12, y + 7, x + 89, y + 30), radius=5, fill="#EFF3F6")
        pen.text((x + 22, y + 8), swatch_id, font=font, fill="#253548")
        left, top = x + (width - swatch.width) // 2, y + 44 + (max_height - swatch.height) // 2
        sheet.paste(swatch, (left, top))
        positions[swatch_id] = [left, top, left + swatch.width, top + swatch.height]
    return sheet, positions


def write_bytes(path, data):
    with path.open("xb") as target:
        target.write(data)


def prepare_variant(baseline, output, placement_dir, supplied, font_path):
    started = perf_counter()
    a_plan = read(baseline / "registration.json")
    b_plan = deepcopy(a_plan)
    sha_a = digest((baseline / "registration.json").read_bytes())
    if sha_a != (baseline / "registration.sha256").read_text().split()[0]:
        raise ValueError("A registration changed")
    position_file = placement_dir / "registration.json"
    layouts = read(position_file)["catalogues"]
    if digest(position_file.read_bytes()) != (placement_dir / "registration.sha256").read_text().split()[0]:
        raise ValueError("Legend layout registration changed")
    font = ImageFont.truetype(str(font_path), 18)
    supplied_png = supplied.read_bytes()
    rendered = {}
    qa = {}
    for family, group in a_plan["catalogues"].items():
        layout = layouts[family]
        if layout["sha256"] != group["sha256"] or list(layout["placements"]) != list(group["samples"]):
            raise ValueError(f"{family}: layout and frozen sample IDs differ")
        with Image.open(BytesIO(checked_asset(baseline, group))) as original:
            swatches = {key: original.crop(pos["pixels"]) for key, pos in layout["placements"].items()}
            sheet, positions = frame_swatches(swatches, font)
            if family == "folder1":
                with Image.open(BytesIO(supplied_png)) as ready:
                    if (ready.format != "PNG" or ready.mode != "RGB" or ready.info
                            or ready.size != sheet.size or ImageChops.difference(sheet, ready).getbbox() is not None):
                        raise ValueError("Supplied folder1 montage differs from the frozen swatches, IDs or approved layout")
                png = supplied_png
            else:
                data = BytesIO()
                sheet.save(data, format="PNG")
                png = data.getvalue()
            with Image.open(BytesIO(png)) as actual:
                for key, ref in swatches.items():
                    if actual.crop(positions[key]).tobytes() != ref.tobytes():
                        raise ValueError(f"{key}: changed swatch pixels")
            qa[family] = {"a_size": original.size, "b_size": sheet.size, "ids_in_order": list(swatches),
                          "pixel_identical_swatches": len(swatches), "a_sha256": group["sha256"],
                          "b_sha256": digest(png), "b_boxes": positions}
            rendered[group["asset"]] = png
            b_plan["catalogues"][family]["sha256"] = digest(png)
    crops = {c["asset"]: checked_asset(baseline, c) for c in a_plan["cases"]}
    if len(crops) != 10 or list(c["id"] for c in a_plan["cases"]) != [r["case"] for r in read(baseline / "results.json")]:
        raise ValueError("Expected the same ten crops in the same order as the saved A responses")

    output.mkdir()
    for name, png in {**crops, **rendered}.items():
        write_bytes(output / name, png)
    (output / "probe").mkdir()
    write_bytes(output / "probe/result.json", (baseline / "probe/result.json").read_bytes())
    write_bytes(output / "tariff.json", (baseline / "tariff.json").read_bytes())
    write_json(output / "registration.json", b_plan)
    sha_b = digest((output / "registration.json").read_bytes())
    write_bytes(output / "registration.sha256", f"{sha_b}  registration.json\n".encode())
    write_json(output / "pairing.json", {
        "baseline": str(baseline.resolve()), "a_registration_sha256": sha_a,
        "a_results_sha256": digest((baseline / "results.json").read_bytes()),
        "a_response_sha256": {c["id"]: digest((baseline / ("response-" + c["id"] + ".json")).read_bytes())
                              for c in a_plan["cases"]},
        "a_timing_sha256": digest((baseline / "timing.json").read_bytes()), "b_registration_sha256": sha_b,
        "folder1_used_original_bytes": True, "supplied_sha256": digest(supplied_png),
        "image_detail_sent": False, "client_resize": False, "new_probes": 0, "probe_source": "A",
        "legends": qa, "offline_design_preparation_s": perf_counter() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "output", "placement_dir", "supplied"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--font", type=Path, default=Path("/System/Library/Fonts/Menlo.ttc"))
    args = parser.parse_args()
    prepare_variant(args.baseline, args.output, args.placement_dir, args.supplied, args.font)
