"""Procedural geological-section images with exact contact geometry.

This creates fictional drawings, not reconstructions of any real subsurface.
Geometry and rendering have independent seeds. Every rendering of a geometry
stays in the same split. No real image or manual contact annotation is read.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


SCHEMA = "synthetic-geological-contacts/v1"
KINDS = ("gentle", "wave", "thin", "lens", "steep", "negative")
PATTERNS = ("dots", "dashes", "triangles", "crosses", "gravel",
            "corners", "hatch", "bricks", "chevrons", "blank")
ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=64)
def font(size):
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_geometry(seed, width=768, height=512, kind=None):
    rng = np.random.default_rng(seed)
    kind = kind or KINDS[int(rng.integers(len(KINDS)))]
    x = np.linspace(-4, width + 4, 257)
    u = x / width
    ground = height * rng.uniform(0.12, 0.20) + rng.uniform(-30, 30) * (u - .5)
    ground += rng.uniform(0, 5) * np.sin(u * np.pi * 2 + rng.uniform(0, 6))
    count = 0 if kind == "negative" else int(rng.integers(2, 6))
    curves = []
    if count:
        levels = np.linspace(.32, .82, count) * height
        shared = rng.uniform(-.20, .20) * width * (u - .5)
        shared += rng.uniform(0, .045) * height * np.sin(u * rng.uniform(2, 5) + rng.uniform(0, 6))
        if kind == "wave":
            shared += rng.uniform(.07, .14) * height * np.sin(u * np.pi * 2 + rng.uniform(0, 6))
        if kind == "thin":
            count = int(rng.integers(6, 11))
            gaps = rng.uniform(9, 36, count)
            levels = height * .27 + np.cumsum(gaps)
            levels = height * .27 + (levels - height * .27) * min(1, height * .57 / gaps.sum())
        for i, level in enumerate(levels):
            y = level + shared
            y += rng.uniform(0, 8) * np.sin(u * rng.uniform(2, 7) + rng.uniform(0, 6))
            floor = ground + 22 if i == 0 else curves[-1] + rng.uniform(4, 9)
            curves.append(np.clip(np.maximum(y, floor), 0, height - 12 - 4 * (count - i)))
        if kind == "steep":
            # A narrow, deep depression: slopes can exceed the earlier tracer's 1.25 limit.
            center = rng.uniform(.40, .60)
            radius = rng.uniform(.11, .20)
            valley = np.exp(-((u - center) / radius) ** 4)
            top = ground + height * .13
            curves = [top + height * .035 * np.sin(u * 5),
                      ground + height * .28 + height * rng.uniform(.34, .48) * valley]
    paths = [{"id": "contact-" + str(i), "points": np.column_stack((x, y)).tolist(), "closed": False}
             for i, y in enumerate(curves)]
    lens = None
    if kind == "lens":
        # A closed lens pinches out inside a layer, not at the sheet edges.
        parent = int(rng.integers(len(curves) + 1))
        upper = ground if parent == 0 else curves[parent - 1]
        lower = np.full_like(x, height - 3) if parent == len(curves) else curves[parent]
        left, right = rng.uniform(.08, .25) * width, rng.uniform(.72, .94) * width
        lx = np.linspace(left, right, 129)
        mid = np.interp(lx, x, (upper + lower) / 2)
        space = np.interp(lx, x, lower - upper)
        bulge = np.sin(np.linspace(0, np.pi, len(lx))) ** .9
        half = np.minimum(space * .30, rng.uniform(10, 23)) * bulge
        points = np.concatenate((np.column_stack((lx, mid - half)),
                                 np.column_stack((lx[::-1], (mid + half)[::-1]))))
        paths.append({"id": "lens", "points": points.tolist(), "closed": True})
        lens = {"parent": parent, "points": points.tolist()}
    wells = []
    for wx in np.linspace(width * .18, width * .84, int(rng.integers(1, 4))):
        wx = float(np.clip(wx + rng.uniform(-30, 30), 30, width - 30))
        collar = float(np.interp(wx, x, ground))
        wells.append({"x": wx, "top": collar, "bottom": float(rng.uniform(.75, .96) * height)})
    return {
        "seed": int(seed), "kind": kind, "width": width, "height": height,
        "ground": np.column_stack((x, ground)).tolist(),
        "contacts": paths, "lens": lens, "wells": wells,
    }


def target_mask(geometry, line_width=3):
    mask = Image.new("L", (geometry["width"], geometry["height"]), 0)
    draw = ImageDraw.Draw(mask)
    for contact in geometry["contacts"]:
        points = [tuple(p) for p in contact["points"]]
        if contact["closed"]:
            points.append(points[0])
        draw.line(points, fill=1, width=line_width, joint="curve")
    return mask


def render(geometry, style_seed, *, supersampling=2, line_width=3):
    rng = np.random.default_rng(style_seed)
    w, h = geometry["width"], geometry["height"]
    ss = supersampling
    image = Image.new("RGB", (w * ss, h * ss), (255, 255, 255))
    valid = Image.new("L", (w, h), 255)
    vdraw = ImageDraw.Draw(valid)

    def scaled(points):
        return [(float(p[0]) * ss, float(p[1]) * ss) for p in points]

    def stroke(draw, points, color, width=1):
        draw.line(scaled(points), fill=color, width=max(1, round(width * ss)), joint="curve")

    def region(points, pattern):
        nonlocal image
        stencil = Image.new("L", image.size, 0)
        ImageDraw.Draw(stencil).polygon(scaled(points), fill=255)
        if rng.random() < .23:
            fill = tuple(int(v) for v in rng.integers(234, 256, 3))
        else:
            fill = (int(rng.integers(246, 256)),) * 3
        texture = Image.new("RGB", image.size, fill)
        draw = ImageDraw.Draw(texture)
        gray = int(rng.integers(20, 120))
        ink = (gray,) * 3
        spacing = float(rng.uniform(18, 44))
        size = spacing * rng.uniform(.13, .30)
        pen = float(rng.uniform(.65, 1.6))
        origin = rng.uniform(0, spacing, 2)
        if pattern != "blank":
            for row, y in enumerate(np.arange(-spacing, h + spacing, spacing) + origin[1]):
                for x in np.arange(-spacing, w + spacing, spacing) + origin[0] + (row % 2) * spacing / 2:
                    x, y = x + rng.uniform(-2, 2), y + rng.uniform(-1.5, 1.5)
                    if pattern == "dots":
                        radius = rng.uniform(.7, 1.6) * ss
                        draw.ellipse((x * ss - radius, y * ss - radius,
                                      x * ss + radius, y * ss + radius), fill=ink)
                    elif pattern == "dashes":
                        stroke(draw, [(x - size, y), (x + size, y)], ink, pen)
                    elif pattern == "triangles":
                        stroke(draw, [(x, y - size), (x - size, y + size),
                                      (x + size, y + size), (x, y - size)], ink, pen)
                    elif pattern == "crosses":
                        stroke(draw, [(x - size, y), (x + size, y)], ink, pen)
                        stroke(draw, [(x, y - size), (x, y + size)], ink, pen)
                    elif pattern == "corners":
                        stroke(draw, [(x, y + size), (x, y - size), (x + size, y - size)], ink, pen)
                    elif pattern == "hatch":
                        stroke(draw, [(x - size, y + size), (x + size, y - size)], ink, pen)
                    elif pattern == "chevrons":
                        stroke(draw, [(x + size, y - size), (x - size, y),
                                      (x + size, y + size)], ink, pen)
                        stroke(draw, [(x - size, y), (x + 2 * size, y)], ink, pen)
                    elif pattern == "bricks":
                        stroke(draw, [(x - spacing / 2, y), (x + spacing / 2, y)], ink, pen)
                        stroke(draw, [(x, y), (x, y + spacing)], ink, pen)
                    elif pattern == "gravel":
                        angles = np.linspace(0, 2 * np.pi, 7)[:-1]
                        radii = rng.uniform(.55, 1.25, len(angles)) * size
                        pts = np.column_stack((x + radii * np.cos(angles) * 1.4,
                                               y + radii * np.sin(angles)))
                        stroke(draw, list(pts) + [pts[0]], ink, pen)
        image = Image.composite(texture, image, stencil)

    open_contacts = [p["points"] for p in geometry["contacts"] if not p["closed"]]
    rows = [geometry["ground"]] + open_contacts + [[[-4, h + 4], [w + 4, h + 4]]]
    patterns = []
    for upper, lower in zip(rows[:-1], rows[1:]):
        # Matching textures on opposite sides are intentional hard examples.
        pattern = patterns[-1] if patterns and rng.random() < .16 else str(rng.choice(PATTERNS))
        patterns.append(pattern)
        region(upper + lower[::-1], pattern)
    if geometry["lens"]:
        region(geometry["lens"]["points"], str(rng.choice(PATTERNS)))
    draw = ImageDraw.Draw(image)
    for path in geometry["contacts"]:
        gray = int(rng.integers(10, 100))
        pts = path["points"] + ([path["points"][0]] if path["closed"] else [])
        stroke(draw, pts, (gray,) * 3, rng.uniform(.8, 2.8))
    stroke(draw, geometry["ground"], (25, 25, 25), rng.uniform(1, 2))

    def text_at(x, y, text, size, color=(25, 25, 25), opaque=False):
        fnt = font(max(7, round(size * ss)))
        xy = (round(x * ss), round(y * ss))
        box = draw.textbbox(xy, text, font=fnt)
        if opaque:
            box = (box[0] - 2 * ss, box[1] - ss, box[2] + 2 * ss, box[3] + ss)
            draw.rectangle(box, fill="white")
            # No loss in an opaque box: the hidden contact cannot be located from pixels.
            vdraw.rectangle(tuple(round(v / ss) for v in box), fill=0)
        draw.text(xy, text, font=fnt, fill=color)

    # Borehole shafts, head triangles, depth ticks and nearby log curves.
    for well in geometry["wells"]:
        x, top, bottom = well["x"], well["top"], well["bottom"]
        stroke(draw, [(x, top), (x, bottom)], (20, 20, 20), rng.uniform(.7, 1.7))
        stroke(draw, [(x - 5, top), (x, top - 15), (x + 5, top), (x - 5, top)], (20,) * 3, 1.8)
        stroke(draw, [(x - 9, bottom), (x + 9, bottom)], (20,) * 3, 2.1)
        text_at(x - 24, max(0, top - 65), str(rng.integers(8000, 9999)), rng.uniform(15, 24))
        text_at(x - 30, max(0, top - 42), str(round(rng.uniform(1150, 1350), 1)), rng.uniform(14, 21))
        text_at(x - 18, min(h - 18, bottom + 3), str(round(rng.uniform(20, 150), 1)), 17)
        for yy in np.arange(top + 30, bottom, 35):
            stroke(draw, [(x - 3, yy), (x + 3, yy)], (40,) * 3, 1)
        for _ in range(int(rng.integers(1, 3))):
            ys = np.linspace(top, bottom, max(12, int(bottom - top)))
            amp = rng.uniform(4, 35)
            xs = x + rng.uniform(9, 45) + amp * np.sin(ys * rng.uniform(.08, .5))
            xs += rng.normal(0, amp * .20, len(xs))
            color = (20, int(rng.integers(80, 150)), 40) if rng.random() < .5 else (45,) * 3
            stroke(draw, np.column_stack((xs, ys)), color, rng.uniform(.6, 1.5))
        if rng.random() < .6:
            yy = top + rng.uniform(10, 35)
            stroke(draw, [(x - 35, yy), (x - 8, yy)], (0, 145, 190), 1.4)
            text_at(x - 35, yy - 20, "4.0", 15, (0, 145, 190))
    # Long non-contact lines are negatives even though they are smooth and dark.
    for _ in range(int(rng.integers(1, 4))):
        y = rng.uniform(h * .22, h * .94)
        xs = np.linspace(0, w, 200)
        ys = y + rng.uniform(-35, 35) * np.sin(xs / w * rng.uniform(2, 7) + rng.uniform(0, 6))
        color = (int(rng.integers(25, 145)),) * 3
        if rng.random() < .35:
            color = (25, int(rng.integers(90, 150)), 45)
        stroke(draw, np.column_stack((xs, ys)), color, rng.uniform(.7, 1.8))
    for _ in range(int(rng.integers(1, 5))):
        text_at(rng.uniform(15, w - 90), rng.uniform(h * .25, h - 35),
                str(rng.choice(["N1", "Q", "12.5", "45.0", "K", "1200", "2-3"])),
                rng.uniform(12, 26), opaque=bool(rng.random() < .45))
    # A partial height ruler and faint horizontal datum levels.
    if rng.random() < .55:
        stroke(draw, [(12, h * .25), (12, h - 10)], (80,) * 3, .7)
        for yy in np.arange(h * .25, h - 10, 60):
            stroke(draw, [(8, yy), (18, yy)], (70,) * 3, .8)
            text_at(20, yy - 8, str(int(1400 - yy)), 10)
    if rng.random() < .45:
        y = rng.uniform(.25, .9) * h
        stroke(draw, [(0, y), (w, y)], (90,) * 3, .9)

    image = image.resize((w, h), Image.Resampling.LANCZOS)
    blur = float(rng.uniform(0, .7))
    if blur > .1:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(image, dtype=np.float32)
    yy, xx = np.mgrid[:h, :w]
    illumination = 1 - rng.uniform(0, .07) * xx / w - rng.uniform(0, .04) * yy / h
    arr = arr * illumination[..., None] + rng.normal(0, rng.uniform(.2, 3.0), arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    jpeg_quality = int(rng.integers(65, 98))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=jpeg_quality)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    return image, target_mask(geometry, line_width), valid, {
        "seed": int(style_seed), "patterns": patterns, "blur_sigma": blur,
        "jpeg_quality": jpeg_quality, "supersampling": ss,
    }


def build_dataset(output, counts, styles, seed=20261205, width=768, height=512, profile="v1"):
    if profile not in ("v1", "symbols"):
        raise ValueError("Unknown rendering profile")
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("Choose a new dataset directory; refusing to overwrite a manifest")
    output.mkdir(parents=True, exist_ok=True)
    samples = []
    for split_index, (split, count) in enumerate(counts.items()):
        folder = output / split
        folder.mkdir(exist_ok=True)
        for index in range(count):
            geom_seed = seed + split_index * 1_000_000 + index
            kind = KINDS[index % len(KINDS)]
            geometry = make_geometry(geom_seed, width, height, kind)
            geometry_id = split + "-" + str(geom_seed)
            geom_file = folder / (geometry_id + ".geometry.json")
            geom_file.write_text(json.dumps(geometry, ensure_ascii=False, separators=(",", ":")))
            for variant in range(styles):
                style_seed = geom_seed * 97 + variant * 100_003
                if profile == "symbols":
                    from render_symbols import render_symbols
                    image, mask, valid, style, symbol_mask = render_symbols(geometry, style_seed)
                else:
                    image, mask, valid, style = render(geometry, style_seed)
                    symbol_mask = None
                stem = geometry_id + "-v" + str(variant)
                paths = {key: folder / (stem + suffix) for key, suffix in
                         [("image", ".png"), ("mask", ".mask.png"), ("valid", ".valid.png")]}
                for key, picture in [("image", image), ("mask", mask), ("valid", valid)]:
                    picture.save(paths[key])
                if symbol_mask is not None:
                    paths["symbols"] = folder / (stem + ".symbols.png")
                    symbol_mask.save(paths["symbols"])
                samples.append({
                    "id": stem, "split": split, "geometry_id": geometry_id, "kind": kind,
                    "geometry_seed": int(geom_seed),
                    "geometry": str(geom_file.relative_to(output)), "style": style,
                    **{key: str(path.relative_to(output)) for key, path in paths.items()},
                    "image_sha256": file_hash(paths["image"]),
                    "mask_sha256": file_hash(paths["mask"]),
                })
            if (index + 1) % 20 == 0 or index == count - 1:
                print(split + ": " + str(index + 1) + "/" + str(count) + " geometries", flush=True)
    manifest = {
        "schema": SCHEMA if profile == "v1" else "synthetic-geological-contacts/v2",
        "profile": profile, "seed": seed, "width": width, "height": height,
        "geometries_per_split": counts, "styles_per_geometry": styles,
        "mask_values": {"background": 0, "contact": 1},
        "valid_values": {"ignore": 0, "valid": 255}, "target_width_px": 3,
        "policy": {
            "target": "Internal lithological contacts, including both sides of lenses",
            "negative": "Surface, boreholes, log curves, labels, symbols and datum lines",
            "occlusion": "Opaque text boxes are ignored; thin crossing strokes remain supervised",
            "split": "Different geometry seeds; all renderings of a geometry stay in one split",
            "limitations": "No faults, overturned folds, real lithological naming or metric calibration",
            "source": "Entirely procedural; no real raster or manual training annotation used",
        },
        "generator_sha256": file_hash(__file__), "samples": samples,
    }
    if profile == "symbols":
        manifest["renderer_sha256"] = file_hash(Path(__file__).with_name("render_symbols.py"))
        manifest["symbol_values"] = {"other_pixels": 0, "nuisance_ink": 255}
        manifest["policy"]["occlusion"] = "Only contact neighbourhood under opaque text is ignored; visible text is a negative"
        manifest["policy"]["symbols"] = "Auxiliary nuisance-ink mask; ground-truth contact pixels take priority at overlaps"
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def preview(output, manifest):
    selected = []
    for kind in KINDS:
        selected.append(next(s for s in manifest["samples"] if s["kind"] == kind))
    panel_w, panel_h = 560, 375
    canvas = Image.new("RGB", (panel_w * 2, panel_h * 3), "#edf0f5")
    for index, sample in enumerate(selected):
        image = Image.open(Path(output) / sample["image"]).convert("RGB")
        mask = np.array(Image.open(Path(output) / sample["mask"])).astype(bool)
        rgb = np.array(image)
        rgb[mask] = np.array([215, 35, 75])
        picture = Image.fromarray(rgb)
        picture.thumbnail((panel_w - 20, panel_h - 42))
        x, y = (index % 2) * panel_w, (index // 2) * panel_h
        canvas.paste(picture, (x + 10, y + 35))
        ImageDraw.Draw(canvas).text((x + 12, y + 8), sample["kind"] + " / target in red",
                                   font=font(18), fill="#172334")
    canvas.save(Path(output).parent / "synthetic-preview.jpg", quality=93)
    first = selected[1]
    siblings = [s for s in manifest["samples"] if s["geometry_id"] == first["geometry_id"]]
    w, h = manifest["width"], manifest["height"]
    pair = Image.new("RGB", (w * (len(siblings) + 1), h + 35), "#edf0f5")
    for i, sample in enumerate(siblings):
        pair.paste(Image.open(Path(output) / sample["image"]), (w * i, 35))
        ImageDraw.Draw(pair).text((w * i + 10, 7), "Rendering " + str(i + 1), font=font(18), fill="#172334")
    mask = Image.open(Path(output) / first["mask"])
    mask = mask.point(lambda p: 255 if p else 0).convert("RGB")
    pair.paste(mask, (w * len(siblings), 35))
    ImageDraw.Draw(pair).text((w * len(siblings) + 10, 7), "Same exact contact mask",
                             font=font(18), fill="#172334")
    pair.save(Path(output).parent / "same-geometry.jpg", quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/synthetic-contacts/dataset")
    parser.add_argument("--train", type=int, default=180, help="Geometry count, not rendering count")
    parser.add_argument("--val", type=int, default=30)
    parser.add_argument("--test", type=int, default=30)
    parser.add_argument("--styles", type=int, default=2)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--profile", choices=("v1", "symbols"), default="v1")
    args = parser.parse_args()
    if min(args.train, args.val, args.test) < 6 or not 1 <= args.styles <= 20:
        parser.error("Each split needs at least six geometries, styles must be 1..20")
    if args.width < 384 or args.height < 320:
        parser.error("Drawings must be at least 384 x 320")
    manifest = build_dataset(args.output, {"train": args.train, "val": args.val, "test": args.test},
                             args.styles, args.seed, args.width, args.height, args.profile)
    preview(args.output, manifest)
    if args.profile == "symbols":
        from render_symbols import symbol_atlas
        symbol_atlas(args.output.parent / "symbol-atlas.png")
    print(json.dumps({"images": len(manifest["samples"]), "manifest": str(args.output / "manifest.json")}))


if __name__ == "__main__":
    main()
