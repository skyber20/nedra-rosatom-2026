"""Чтение выбранной страницы и сохранение исходного контекста."""

from dataclasses import dataclass
from io import BytesIO
from math import isfinite, sqrt
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError
from pypdf import PdfReader, PdfWriter


@dataclass
class Sheet:
    image: Image.Image
    info: dict
    warnings: list


def pixel_pitch(width_mm, height_mm, size):
    if not all(isfinite(v) and v > 0 for v in (width_mm, height_mm)):
        return None
    return {"horizontal": width_mm/size[0], "vertical": height_mm/size[1]}


def recorded_pixel_pitch(source, extraction):
    """Resolve native print dimensions for new manifests and saved single-page PDF extracts."""
    if "pixel_pitch_mm" in source:
        return source["pixel_pitch_mm"]
    if (source.get("method") != "native_pdf_jpeg" or not source.get("pdf_image")
            or not source.get("page_file") or not source.get("pdf_placement_pt")):
        return None
    path = extraction / source["page_file"]
    if not path.is_file():
        return None
    reader = PdfReader(path)
    if len(reader.pages) != 1:
        return None
    page = reader.pages[0]
    resources = page["/Resources"]
    if "/XObject" not in resources or source["pdf_image"] not in resources["/XObject"]:
        return None
    obj = resources["/XObject"][source["pdf_image"]]
    if obj.get("/Subtype") != "/Image":
        return None
    size = [int(obj["/Width"]), int(obj["/Height"])]
    if size != source.get("size_px"):
        return None
    x, y, right, bottom = source["pdf_placement_pt"]
    try:
        mm = float(page.get("/UserUnit", 1)) * 25.4/72
    except (TypeError, ValueError, OverflowError):
        return None
    return pixel_pitch((right-x)*mm, (bottom-y)*mm, size)


def image_pixel_pitch(image, orientation):
    """Physical millimetres per upright pixel, only with an explicit density unit."""
    exif = image.getexif()
    if image.format == "PNG" and image.info.get("dpi"):
        density, unit_mm = image.info["dpi"], 25.4
    elif image.format == "JPEG" and image.info.get("jfif_unit") in (1, 2):
        density = image.info.get("jfif_density")
        unit_mm = 25.4 if image.info["jfif_unit"] == 1 else 10
    elif exif.get(296) in (2, 3):
        density = (exif.get(282), exif.get(283))
        unit_mm = 25.4 if exif[296] == 2 else 10
    else:
        return None
    try:
        x, y = map(float, density)
        if not (isfinite(x) and isfinite(y) and x > 0 and y > 0):
            return None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if orientation in (5, 6, 7, 8):
        x, y = y, x
    return {"horizontal": unit_mm/x, "vertical": unit_mm/y}


def rgb_pixels(image, profile):
    standard = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    warnings = []
    if "A" in image.getbands() or image.mode == "P" and "transparency" in image.info:
        rgba = image.convert("RGBA")
        solid = Image.new("RGBA", image.size, "white")
        solid.alpha_composite(rgba)
        image = solid.convert("RGB")
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(BytesIO(profile))
            if image.mode == "RGB" and "srgb" in ImageCms.getProfileDescription(source).lower():
                return image, warnings
            return ImageCms.profileToProfile(image, source, standard, outputMode="RGB"), warnings
        except (ImageCms.PyCMSError, OSError, ValueError):
            warnings.append("invalid_or_incompatible_color_profile")
    if image.mode == "CMYK":
        warnings.append("cmyk_without_usable_profile")
    if image.mode.startswith("I;16"):
        image = Image.fromarray((np.asarray(image, dtype=np.uint32)//257).astype("uint8"))
    return image.convert("RGB"), warnings


def _has_sheet_frame(data):
    with Image.open(BytesIO(data)) as image:
        image.draft("L", (1000, 850))
        image.thumbnail((1000, 850))
        ink = np.asarray(image.convert("L")) < 183
    xs = np.flatnonzero(ink.mean(0) > .54)
    ys = np.flatnonzero(ink.mean(1) > .25)
    return bool(len(xs) > 1 and len(ys) > 1 and xs[-1]-xs[0] > .18*ink.shape[1]
                and ys[-1]-ys[0] > .48*ink.shape[0])


def native_scans(page, text_bounds=()):
    # Only image scans with a white backing. Render pages with text, strokes,
    # other paint or transformed placements to preserve visible overlays.
    keys = page.images.keys()
    if not keys or any(not isinstance(k, str) for k in keys) or page.rotation or page.get("/Annots"):
        return None
    contents = page.get_contents()
    if contents is None:
        return None
    allowed = {b"q", b"Q", b"cm", b"re", b"W", b"W*", b"n", b"m", b"l", b"h", b"ri",
               b"cs", b"sc", b"scn", b"g", b"rg", b"f", b"f*", b"Do",
               b"BT", b"ET", b"Tm", b"Tf", b"Tj"}
    draws = []
    white = False
    matrix = (1., 1., 0., 0.)
    stack = []
    text_bounds = iter(text_bounds)
    white_backings = []
    points = []
    for args, op in contents.operations:
        if op not in allowed:
            return None
        if op == b"q":
            stack.append((white, matrix))
        elif op == b"Q":
            if not stack:
                return None
            white, matrix = stack.pop()
        elif op in (b"sc", b"scn", b"g", b"rg"):
            white = all(value == 1 for value in args)
        elif op == b"cs":
            white = False
        if op in (b"f", b"f*") and not white:
            return None
        if op in (b"m", b"l"):
            sx, sy, x, y = matrix
            point = (x+sx*float(args[0]), y+sy*float(args[1]))
            if op == b"m":
                points = []
            points.append(point)
        if op == b"n":
            points = []
        if op in (b"f", b"f*") and len(points) == 4:
            xs, ys = {p[0] for p in points}, {p[1] for p in points}
            if len(xs) == len(ys) == 2 and len(set(points)) == 4:
                white_backings.append((min(xs), min(ys), max(xs), max(ys)))
        if op == b"Tj":
            box = next(text_bounds, None)
            if not white or box is None or not any(
                a <= box[0] and b <= box[1] and c >= box[2] and d >= box[3]
                for a, b, c, d in white_backings
            ):
                return None
        if op == b"cm":
            a, b, c, d, e, f = map(float, args)
            if a <= 0 or d <= 0 or b or c:
                return None
            sx, sy, x, y = matrix
            matrix = (sx*a, sy*d, x+sx*e, y+sy*f)
        if op == b"Do":
            sx, sy, x, y = matrix
            draws.append((str(args[0]), (x, y, x+sx, y+sy)))
            white_backings.clear()
    if len(draws) != len(keys) or {name for name, _ in draws} != set(keys):
        return None
    result = []
    for key, box in sorted(draws, key=lambda item: (-item[1][3], item[1][0])):
        obj = page["/Resources"]["/XObject"][key]
        if "/DCTDecode" not in obj.get("/Filter", []) or "/SMask" in obj or "/Mask" in obj:
            return None
        data = obj.get_data()
        if len(draws) > 1:
            if not _has_sheet_frame(data):
                return None
            for _, _, _, old in result:
                dx = min(box[2], old[2])-max(box[0], old[0])
                dy = min(box[3], old[3])-max(box[1], old[1])
                # Adjacent complete framed scans can overlap along their paper margins.
                if dx > .035*min(box[2]-box[0], old[2]-old[0]) and dy > .035*min(box[3]-box[1], old[3]-old[1]):
                    return None
        color = obj.get("/ColorSpace")
        profile = color[1].get_object().get_data() if isinstance(color, list) and color[0] == "/ICCBased" else None
        result.append((data, profile, key, box))
    return result


def read_pdf_sources(path, number, context, *, separate=True, pdf_image=None):
    pdf = PdfReader(path)
    if pdf.is_encrypted or not 1 <= number <= len(pdf.pages):
        raise ValueError("Выберите существующую страницу незашифрованного PDF.")
    page = pdf.pages[number-1]
    try:
        mm_per_unit = float(page.get("/UserUnit", 1))*25.4/72
    except (ValueError, TypeError, OverflowError):
        mm_per_unit = 0  # Physical size is unknown. The image can still be processed.
    writer = PdfWriter()
    writer.add_page(page)
    with (context / "page.pdf").open("wb") as f:
        writer.write(f)
    info = {"page": number, "page_count": len(pdf.pages), "page_file": "context/page.pdf"}
    if pdf_image:
        # The benchmark identifies one embedded drawing even when the PDF page
        # has another drawing, text, or a separately placed legend next to it.
        from pypdf import Transformation
        obj = page["/Resources"]["/XObject"][pdf_image]
        if obj.get("/Subtype") != "/Image" or "/DCTDecode" not in obj.get("/Filter", []):
            raise ValueError(f"Expected a JPEG raster, got {pdf_image}")
        data = obj.get_data()
        (context / "source.jpg").write_bytes(data)
        transforms = []; active = Transformation(); placement = None
        for operands, operator in page.get_contents().operations:
            if operator == b"q": transforms.append(active)
            elif operator == b"Q" and transforms: active = transforms.pop()
            elif operator == b"cm": active = Transformation(tuple(map(float,operands))).transform(active)
            elif operator == b"Do" and str(operands[0]) == pdf_image:
                placement = active.ctm; break
        with Image.open(BytesIO(data)) as original:
            color=obj.get("/ColorSpace")
            profile=color[1].get_object().get_data() if isinstance(color,list) and color[0]=="/ICCBased" else original.info.get("icc_profile")
            rgb,warnings=rgb_pixels(original,profile)
            if rgb is original: rgb=original.copy()
        pitch={}
        if placement:
            a,b,c,d,_,_=placement
            pitch=pixel_pitch(sqrt(a*a+b*b)*mm_per_unit, sqrt(c*c+d*d)*mm_per_unit,rgb.size)
        yield Sheet(rgb,dict(info,method="native_pdf_jpeg",source="context/source.jpg",pixel_pitch_mm=pitch,
                             pdf_image=pdf_image,pdf_transform_pt=placement),warnings)
        return
    import pypdfium2 as pdfium
    text_bounds = []
    contents = page.get_contents()
    if contents is not None and any(op == b"Tj" for _, op in contents.operations):
        with pdfium.PdfDocument(path) as document:
            pg = document[number-1]
            try:
                text_bounds = [obj.get_bounds() for obj in pg.get_objects() if obj.type == pdfium.raw.FPDF_PAGEOBJ_TEXT]
            finally:
                pg.close()
    scans = native_scans(page, text_bounds)
    if scans and (len(scans) == 1 or separate):
        for i, (data, profile, key, placement) in enumerate(scans, 1):
            name = "source.jpg" if len(scans) == 1 else f"source-{i:02d}.jpg"
            (context / name).write_bytes(data)
            with Image.open(BytesIO(data)) as image:
                rgb, warnings = rgb_pixels(image, profile or image.info.get("icc_profile"))
                if rgb is image:
                    rgb = image.copy()
            x0, y0, x1, y1 = placement
            pitch = pixel_pitch((x1-x0)*mm_per_unit, (y1-y0)*mm_per_unit, rgb.size)
            yield Sheet(rgb, dict(info, method="native_pdf_jpeg", source="context/"+name, pixel_pitch_mm=pitch,
                                  pdf_image=key, pdf_placement_pt=placement), warnings)
        return
    with pdfium.PdfDocument(path) as document:
        pg = document[number-1]
        try:
            w, h = pg.get_size()
            scale = min(300/72, sqrt(65_000_000 / (w*h)))
            bitmap = pg.render(scale=scale)
            try:
                image = bitmap.to_pil().convert("RGB")
            finally:
                bitmap.close()
        finally:
            pg.close()
    info.update(method="rendered_pdf_page", render_dpi=round(72*scale, 3), source="context/page.pdf",
                pixel_pitch_mm=pixel_pitch(w*mm_per_unit, h*mm_per_unit, image.size))
    yield Sheet(image, info, ["coordinates_refer_to_rendered_pdf"])


def load_sources(path, number, context, *, separate=True, pdf_image=None):
    path = Path(path)
    with path.open("rb") as f:
        is_pdf = b"%PDF-" in f.read(1024)
    if is_pdf:
        yield from read_pdf_sources(path, number, context, separate=separate, pdf_image=pdf_image)
        return
    try:
        image = Image.open(path)
    except UnidentifiedImageError as error:
        raise ValueError("Поддерживаются PNG, JPEG, TIFF и PDF.") from error
    with image:
        ext = {"PNG": "png", "JPEG": "jpg", "TIFF": "tif"}.get(image.format)
        if not ext:
            raise ValueError("Поддерживаются PNG, JPEG, TIFF и PDF.")
        if not 1 <= number <= getattr(image, "n_frames", 1):
            raise ValueError("Номер страницы выходит за границы файла.")
        image.seek(number-1)
        target = context / ("source." + ext)
        shutil.copyfile(path, target)
        orientation = image.getexif().get(274, 1)
        oriented = ImageOps.exif_transpose(image)
        rgb, warnings = rgb_pixels(oriented, image.info.get("icc_profile"))
        info = dict(method="native_image", source="context/" + target.name, page=number,
                    page_count=getattr(image, "n_frames", 1), exif_orientation=orientation)
        pitch = image_pixel_pitch(image, orientation)
        if pitch:
            info["pixel_pitch_mm"] = pitch
        yield Sheet(rgb, info, warnings)


def load_saved_pixels(directory, source):
    """Reopen the same upright frame for measurements in source coordinates."""
    path = directory / source["source"]
    if source["method"] == "rendered_pdf_page":
        import pypdfium2 as pdfium
        with pdfium.PdfDocument(path) as document:
            page = document[0]
            try:
                w, h = page.get_size()
                bitmap = page.render(scale=min(300/72, sqrt(65_000_000/(w*h))))
                try:
                    return bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page.close()
    with Image.open(path) as original:
        if source["method"] == "native_image":
            original.seek(source["page"]-1)
            oriented = ImageOps.exif_transpose(original)
        else:
            oriented = original
        rgb, _ = rgb_pixels(oriented, original.info.get("icc_profile"))
        return rgb.copy() if rgb is original else rgb


def load_source(path, number, context):
    """Одиночное изображение страницы для вызывающего кода прежней версии."""
    return next(load_sources(path, number, context, separate=False))
