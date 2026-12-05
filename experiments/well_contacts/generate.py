"""Generate full sections and native well strips with exact point targets."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, __version__ as pillow_version

from experiments.well_contacts.atlas import sha256, write_json
from experiments.well_contacts.geometry import strip_annotation
from experiments.well_contacts.field_noise import decorate
from experiments.synthetic_contacts.generate import make_geometry, font

KINDS = ("gentle", "wave", "thin", "lens", "steep", "negative")
FIELD_KINDS = ("gentle", "wave", "thin", "lens", "thin_lens", "steep", "negative")
PROFILES = ("legacy", "field-v2")


def geometry_for(seed, kind, width=768, height=768, profile="legacy"):
    if profile not in PROFILES:
        raise ValueError("Unknown rendering profile")
    geometry = make_geometry(seed, width, height, "lens" if kind == "thin_lens" else kind)
    geometry["kind"] = kind
    rng = np.random.default_rng(seed + 71)
    if kind == "thin":
        x = np.linspace(-4, width+4, 257)
        common = height*.36 + .09*(x-width/2) + 18*np.sin(x/120)
        # Include genuinely difficult 2/3/5 px layers, not only 9+ px layers.
        offsets = [0., float(rng.choice([2, 3, 5])), 55., 63., 170., 175., 230.]
        if profile == "field-v2":
            gap = float(rng.choice([2, 3, 5, 8, 12, 24]))
            offsets = [0., gap, 70., 70.+float(rng.choice([3, 5, 12, 24])), 190., 195., 250.]
        geometry["contacts"] = [{"id": f"contact-{i}", "closed": False,
                                 "points": np.column_stack((x, common+offset)).tolist()}
                                for i, offset in enumerate(offsets)]
    if kind == "thin_lens":
        old = np.asarray(geometry["lens"]["points"])
        half_count = len(old)//2
        upper, lower = old[:half_count], old[half_count:][::-1]
        mid = (upper[:, 1]+lower[:, 1])/2
        maximum_gap = float(rng.choice([3, 5, 8, 12, 24]))
        half = maximum_gap*.5*np.sin(np.linspace(0, np.pi, half_count))**.7
        lens = np.concatenate((np.column_stack((upper[:, 0], mid-half)),
                               np.column_stack((upper[::-1, 0], (mid+half)[::-1])))).tolist()
        geometry["lens"]["points"] = lens
        geometry["lens"]["maximum_gap_px"] = maximum_gap
        next(c for c in geometry["contacts"] if c["closed"])["points"] = lens
    gx, gy = np.asarray(geometry["ground"]).T
    geometry["wells"] = [{"x": float(x), "top": float(np.interp(x, gx, gy)),
                          "bottom": float(height-rng.uniform(30, 60))}
                         for x in (width*.23+rng.uniform(-12, 12), width*.5+rng.uniform(-12, 12),
                                   width*.77+rng.uniform(-12, 12))]
    return geometry


def load_bank(atlas):
    manifest = json.loads((Path(atlas)/"manifest.json").read_text())
    bank = []
    for item in manifest["glyphs"]:
        path = Path(atlas)/item["image"]
        if sha256(path) != item["sha256"]:
            raise ValueError("Glyph checksum changed")
        rgb = np.asarray(Image.open(path).convert("RGB"))
        # Use black-ink opacity, keeping scan antialiasing. Original RGB remains
        # in the atlas; this explicit conversion is a rendering transform.
        alpha = 255-rgb.max(2)
        bank.append((item, Image.fromarray(alpha)))
    return bank


def load_textures(path):
    """Optional external/Qwen texture tiles; they never supply geometry/labels."""
    if path is None:
        return []
    root = Path(path).resolve()
    manifest = json.loads((root/"manifest.json").read_text())
    tiles = []
    for record in manifest["tiles"]:
        image_path = (root/record["image"]).resolve()
        if not image_path.is_relative_to(root) or sha256(image_path) != record["sha256"]:
            raise ValueError("Invalid texture path/hash")
        im = Image.open(image_path).convert("RGB")
        if min(im.size) < 16 or max(im.size) > 2048:
            raise ValueError("Texture dimensions must be between 16 and 2048")
        tiles.append((record, im.copy()))
    if not tiles:
        raise ValueError("Empty external texture bank")
    return tiles


def render(geometry, style_seed, bank, textures=(), ss=3, profile="legacy", nuisance="cluttered"):
    if profile not in PROFILES or nuisance not in ("quiet", "cluttered"):
        raise ValueError("Unknown profile or nuisance variant")
    rng = np.random.default_rng(style_seed)
    w, h = geometry["width"], geometry["height"]
    image = Image.new("RGB", (w*ss, h*ss), "white")
    target = Image.new("L", (w, h), 0)
    valid = Image.new("L", (w, h), 255)
    styles = []

    def points(path):
        # Pixel-centre mapping for PIL's downsampling grid.
        return [((x+.5)*ss-.5, (y+.5)*ss-.5) for x, y in path]

    def line(draw, path, ink, width):
        draw.line(points(path), fill=ink, width=max(1, round(width*ss)), joint="curve")

    def region(path, index):
        nonlocal image
        spec, glyph = bank[index]
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).polygon(points(path), fill=255)
        texture = Image.new("RGB", image.size, "white")
        scale = float(rng.choice([.35, .5, .7, 1.0, 1.3] if profile == "field-v2" else [.35, .5, .7, 1.0]))
        ink = (int(rng.integers(25, 185) if profile == "field-v2" else rng.integers(20, 125)),)*3
        alpha = glyph.resize((max(2, round(glyph.width*scale*ss)),
                              max(2, round(glyph.height*scale*ss))), Image.Resampling.LANCZOS)
        spacing = np.asarray(spec["spacing_px"])*scale
        if profile == "field-v2":
            spacing *= rng.uniform(.8, 1.35, 2)
        ox, oy = rng.uniform(0, spacing)
        lo, hi = max(0, min(p[1] for p in path)), min(h, max(p[1] for p in path))
        for row, y in enumerate(np.arange(lo-spacing[1]+oy, hi+spacing[1], spacing[1])):
            for x in np.arange(-spacing[0]+ox, w+spacing[0], spacing[0]):
                xx = x+(row % 2)*spacing[0]/2+rng.uniform(-1.5, 1.5)
                texture.paste(ink, (round(xx*ss-alpha.width/2), round(y*ss-alpha.height/2)), alpha)
        style = {"glyph": spec["id"], "source_glyph_sha256": spec["sha256"], "scale": scale,
                 "spacing_px": spacing.tolist()}
        if profile == "field-v2" and rng.random() < .25:
            # Procedural short diagonal hatch, clipped to this known region.
            # This is an additional style, not a claim of identical GOST ink.
            hatch_draw = ImageDraw.Draw(texture)
            pitch = float(rng.uniform(16, 32))
            length = float(rng.uniform(18, 44))
            for yy in np.arange(lo-pitch, hi+pitch, pitch):
                for xx in np.arange(-pitch, w+pitch, pitch):
                    xx += rng.uniform(-4, 4)
                    line(hatch_draw, [(xx-length*.25, yy+length*.5),
                                      (xx+length*.25, yy-length*.5)], (int(rng.integers(90, 180)),)*3, .55)
            style["procedural_hatch"] = {"pitch_px": pitch, "length_px": length}
        if textures and rng.random() < .35:
            record, tile = textures[int(rng.integers(len(textures)))]
            tile = tile.resize((tile.width*ss, tile.height*ss), Image.Resampling.NEAREST)
            for y in range(0, h*ss, tile.height):
                for x in range(0, w*ss, tile.width):
                    texture.paste(tile, (x, y))
            style["external_texture_sha256"] = record["sha256"]
        image = Image.composite(texture, image, mask)
        styles.append(style)

    paths = [c["points"] for c in geometry["contacts"] if not c["closed"]]
    rows = [geometry["ground"]] + paths + [[[-4, h+4], [w+4, h+4]]]
    last = None
    for upper, lower in zip(rows[:-1], rows[1:]):
        index = last if last is not None and rng.random() < .2 else int(rng.integers(len(bank)))
        region(upper+lower[::-1], index)
        last = index
    if geometry["lens"]:
        region(geometry["lens"]["points"], int(rng.integers(len(bank))))
    draw = ImageDraw.Draw(image)
    truth_draw = ImageDraw.Draw(target)
    widths = []
    for contact in geometry["contacts"]:
        path = contact["points"] + ([contact["points"][0]] if contact["closed"] else [])
        width = float(rng.choice([.5, .65, .9, 1.2, 1.8] if profile == "field-v2" else [.8, 1., 1.3, 1.8, 2.4]))
        widths.append(width)
        line(draw, path, (int(rng.integers(25, 150) if profile == "field-v2" else rng.integers(5, 75)),)*3, width)
        truth_draw.line([(int(np.floor(x+.5)), int(np.floor(y+.5))) for x, y in path], fill=1, width=1)
    line(draw, geometry["ground"], (20,)*3, 1.2)

    def text(x, y, value, size=12, opaque=False):
        xy = ((x+.5)*ss-.5, (y+.5)*ss-.5)
        ft = font(round(size*ss))
        box = draw.textbbox(xy, value, font=ft)
        if opaque:
            draw.rectangle(box, fill="white")
            ImageDraw.Draw(valid).rectangle(tuple(round(v/ss) for v in box), fill=0)
        draw.text(xy, value, font=ft, fill=(30,)*3)

    for well in geometry["wells"]:
        x, top, bottom = well["x"], well["top"], well["bottom"]
        line(draw, [(x, top), (x, bottom)], (25,)*3, rng.uniform(.7, 1.5))
        line(draw, [(x-4, top), (x, top-11), (x+4, top), (x-4, top)], (20,)*3, 1.)
        line(draw, [(x-5, bottom), (x+5, bottom)], (25,)*3, 1.)
        text(x-18, top-40, str(rng.integers(3500, 9000)), 11)
        text(x-23, top-25, f"{rng.uniform(1100, 1300):.2f}", 10)
        text(x-12, bottom+5, f"{rng.uniform(100, 300):.1f}", 10)
        if profile == "field-v2":
            continue
        if rng.random() < .8:
            ys = np.arange(top, bottom, .7)
            xs = x+rng.uniform(5, 13)+rng.uniform(3, 13)*np.abs(rng.normal(size=len(ys)))
            xs += 6*np.sin(ys/rng.uniform(10, 45))
            line(draw, np.column_stack((xs, ys)), (45,)*3, .6)
        level = top+rng.uniform(25, 80)
        line(draw, [(x-29, level), (x-7, level)], (0, 140, 175), 1.)
        line(draw, [(x-10, level-8), (x-10, level)], (0, 140, 175), 1.5)
        text(x-32, level-21, f"{rng.uniform(5, 98):.1f}", 10)
    for y in (np.arange(h*.27, h*.94, h*.28) if profile == "legacy" else []):
        line(draw, [(0, y), (w, y)], (100,)*3, .7)
        text(w-72, y-17, f"{1400-int(y)} m", 11)
    # Nuisance lines retain a visible reason to be non-geological: short dashed
    # leaders, datum labels, and logs. No arbitrary full contact-shaped negatives.
    for _ in range(12):
        x, y = rng.uniform(10, w-70), rng.uniform(h*.22, h-50)
        for dx in range(0, 45, 11):
            line(draw, [(x+dx, y+dx*.18), (x+dx+6, y+(dx+6)*.18)], (105,)*3, .7)
    for _ in range(6):
        x, y = rng.uniform(10, w-50), rng.uniform(h*.22, h-40)
        text(x, y, str(rng.choice(["N1", "PZ3", "βN", "γPR", "Q"])),
             int(rng.integers(10, 16)), opaque=bool(rng.random() < .25))
    decorations = (decorate(image, geometry, style_seed+70000019, ss, nuisance == "cluttered")
                   if profile == "field-v2" else None)
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    # The one-pixel auxiliary target keeps 2 px thin layers separable. Point
    # evaluation always uses the unrounded vector coordinates, not this mask.
    blur = float(rng.choice([0., .25, .5, .8]))
    image = image.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(image, dtype=np.float32)
    arr *= np.linspace(1., rng.uniform(.94, 1.), w)[None, :, None]
    arr += rng.normal(0, rng.uniform(0, 2), arr.shape)
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    quality = int(rng.choice([65, 80, 92, 98]))
    stream = BytesIO()
    image.save(stream, "JPEG", quality=quality)
    stream.seek(0)
    image = Image.open(stream).convert("RGB")
    return image, target, valid, {"seed": style_seed, "regions": styles, "boundary_widths_px": widths,
                                 "blur_sigma_px": blur, "jpeg_quality": quality, "supersampling": ss,
                                 "profile": profile, "nuisance_variant": nuisance if decorations else "legacy",
                                 "decorations": decorations,
                                 "coordinate_map": "u=(x+0.5)*ss-0.5; native vector coordinates unchanged"}


def build_dataset(output, atlas, counts, styles=2, seed=202612051, texture_bank=None, profile="legacy"):
    if styles < 1 or any(n < 0 for n in counts.values()) or sum(counts.values()) < 1:
        raise ValueError("Nonempty counts and positive styles required")
    if profile not in PROFILES or (profile == "field-v2" and styles % 2):
        raise ValueError("field-v2 requires complete quiet/cluttered style pairs")
    output, atlas = Path(output), Path(atlas)
    bank, textures = load_bank(atlas), load_textures(texture_bank)
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("scenes", "train", "val", "test"):
        (output/folder).mkdir()
    records = []
    for split_index, split in enumerate(("train", "val", "test")):
        for i in range(counts.get(split, 0)):
            geometry_seed = seed+split_index*100000+i
            kinds = FIELD_KINDS if profile == "field-v2" else KINDS
            kind = kinds[i % len(kinds)]
            geometry = geometry_for(geometry_seed, kind, profile=profile)
            geometry_name = f"scenes/{geometry_seed}.json"
            write_json(output/geometry_name, geometry)
            for style in range(styles):
                style_seed = geometry_seed*13+(style//2 if profile == "field-v2" else style)
                nuisance = "quiet" if profile == "field-v2" and style % 2 == 0 else "cluttered"
                rgb, mask, valid, info = render(geometry, style_seed, bank, textures, profile=profile, nuisance=nuisance)
                scene_name = f"scenes/{geometry_seed}-{style}.png"
                rgb.save(output/scene_name)
                scene_hash = sha256(output/scene_name)
                write_json(output/f"scenes/{geometry_seed}-{style}.style.json", info)
                for well_index, well in enumerate(geometry["wells"]):
                    x0 = int(np.floor(well["x"]))-128
                    bbox = (x0, 0, x0+256, geometry["height"])
                    name = f"{split}-{i:04d}-s{style}-w{well_index}"
                    paths = {key: f"{split}/{name}{suffix}" for key, suffix in
                             (("image", ".png"), ("mask", ".mask.png"), ("valid", ".valid.png"),
                              ("annotation", ".json"))}
                    for key, source in (("image", rgb), ("mask", mask), ("valid", valid)):
                        source.crop(bbox).save(output/paths[key])
                    annotation = strip_annotation(geometry, well_index, bbox, np.asarray(valid))
                    annotation.update({"source_scene": scene_name, "source_sha256": scene_hash,
                                       "geometry_seed": geometry_seed, "style_seed": style_seed,
                                       "nuisance_variant": info["nuisance_variant"],
                                       "decorations": info["decorations"]})
                    write_json(output/paths["annotation"], annotation)
                    point_y = np.array([p["point_px"][1] for p in annotation["intersections"]], dtype=np.float32)
                    rows = np.arange(geometry["height"], dtype=np.float32)
                    heatmap = (np.exp(-.5*((rows[:, None]-point_y[None, :])/.6)**2).max(1)
                               if len(point_y) else np.zeros_like(rows))
                    np.savez_compressed(output/f"{split}/{name}.points.npz", y_px=point_y,
                                        heatmap=heatmap, shaft_x_px=np.float32(annotation["shaft"]["x"]))
                    records.append(dict(id=name, split=split, kind=kind, geometry_seed=geometry_seed,
                                        geometry=geometry_name, style_seed=style_seed,
                                        nuisance_variant=info["nuisance_variant"],
                                        style_pair=f"{geometry_seed}-{style//2}" if profile == "field-v2" else None, **paths,
                                        **{key+"_sha256": sha256(output/path) for key, path in paths.items()}))
            if (i+1) % 12 == 0:
                print(json.dumps({"split": split, "geometries": i+1}), flush=True)
    manifest = {
        "schema": "well-contact-strips/v1", "seed": seed, "styles": styles, "geometry_counts": counts,
        "profile": profile, "style_pairing": "same base drawing, quiet/cluttered decorations" if profile == "field-v2" else None,
        "split_counts": dict(Counter(r["split"] for r in records)), "samples": records,
        "target_width_px": 1, "strip_size_px": [256, 768], "atlas_manifest_sha256": sha256(atlas/"manifest.json"),
        "texture_manifest_sha256": sha256(Path(texture_bank)/"manifest.json") if texture_bank else None,
        "python": sys.version, "platform": platform.platform(), "pillow": pillow_version, "numpy": np.__version__,
        "code_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
        "policy": {"split_unit": "full geometry including all wells and rendering variants",
                   "test_domain": "new synthetic geometry, same declared source-legend style bank",
                   "real_test": "not provided; do not infer real-scan accuracy",
                   "shaft": "exact supplied synthetic axis; well detection is not evaluated",
                   "generative_models": "optional texture assets clipped to known polygons, boundary ink rendered afterwards",
                   "supervision": "vector crossings at native pixel centres; no meters/calibration"},
    }
    write_json(output/"manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--val", type=int, default=24)
    parser.add_argument("--test", type=int, default=48)
    parser.add_argument("--styles", type=int, default=2)
    parser.add_argument("--seed", type=int, default=202612051)
    parser.add_argument("--texture-bank", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="legacy")
    args = parser.parse_args()
    manifest = build_dataset(args.output, args.atlas, {s: getattr(args, s) for s in ("train", "val", "test")},
                             args.styles, args.seed, args.texture_bank, args.profile)
    print(json.dumps({"split_counts": manifest["split_counts"]}))
