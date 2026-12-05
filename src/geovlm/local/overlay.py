from PIL import Image, ImageDraw, ImageFont

from .raster import Axis, strip_box


def _font(size):
    for name in ("Arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _wrap(draw, xy, text, font, max_width, color):
    x, y = xy
    line = ""
    for word in text.split():
        proposal = f"{line} {word}".strip()
        if line and draw.textlength(proposal, font=font) > max_width:
            draw.text((x, y), line, font=font, fill=color)
            y += font.size + 2
            line = ""
        line = f"{line} {word}".strip()
    draw.text((x, y), line, font=font, fill=color)
    return y + font.size + 2


def _swatch(canvas, source, box, xy, size):
    chip = source.crop(box)
    chip.thumbnail(size, Image.Resampling.LANCZOS)
    canvas.paste(chip, (xy[0] + (size[0] - chip.width)//2, xy[1] + (size[1] - chip.height)//2))
    ImageDraw.Draw(canvas).rectangle((*xy, xy[0]+size[0], xy[1]+size[1]), outline="#bdc7c7")


def render_overlay(sheet, legend, axes, wells, output, tolerance_m):
    panel = 848
    width = max(panel * len(wells) + 32, 900)
    start_y = 146
    max_height = max(a.toe[1] - a.collar[1] for a in axes.values()) + 61
    footer_y = start_y + max_height + 32
    compounds = [(number, row) for number, result in wells.items() for row in result["textures"]["organizer"]
                 if row["expected"].get("compound")]
    canvas = Image.new("RGB", (width, footer_y + 64 + 82 * len(compounds)), "white")
    draw = ImageDraw.Draw(canvas)
    navy, gray = "#172f3a", "#485f69"
    hit, miss, extra, official = "#00796b", "#bb640e", "#c13162", "#7046a1"
    title, sub, small, tiny = _font(28), _font(18), _font(15), _font(13)
    draw.text((18, 12), "Штриховки и контакты на двух скважинах", font=title, fill=navy)
    draw.text((18, 54), f"Контакты на исходном растре  •  допуск ±{tolerance_m:g} м  •  координата y растёт вниз",
              font=sub, fill=gray)
    x = 20
    for label, color in (("Совпадение", hit), ("Пропуск ручной границы", miss),
                         ("Лишняя автоматическая", extra), ("Подошва в таблице организаторов", official)):
        draw.line((x, 95, x+24, 95), fill=color, width=4)
        draw.text((x+30, 85), label, font=small, fill=color)
        x += 53 + round(draw.textlength(label, font=small))
    for index, (number, axis) in enumerate(axes.items()):
        x0 = 16 + index * panel
        result = wells[number]
        draw.text((x0, 115), f"Скважина {number}", font=sub, fill=navy)
        box = strip_box(sheet, axis, 207, 27)
        native = sheet.crop(box)
        ix, iy = x0+37, start_y
        canvas.paste(native, (ix, iy))
        draw.rectangle((ix, iy, ix+native.width, iy+native.height), outline="#d1dddd")
        comp = result["contact_comparison"]["manual"]["metres"]
        manual_ok = {p["expected_y"] for p in comp["pairs"]}
        auto_ok = {p["actual_y"] for p in comp["pairs"]}
        last_label = iy - 20
        for value in sorted(manual_ok | set(comp["missed_y"])):
            y = iy + round(value) - box[1]
            mx = ix + round(axis.x(value)) - box[0]
            color = hit if value in manual_ok else miss
            label_y = max(y, last_label + tiny.size + 2)
            draw.text((x0, label_y-7), str(round(value)), font=tiny, fill=color)
            draw.line((ix-8, label_y, ix+2, y), fill=color)
            last_label = label_y
            draw.line((ix+2, y, ix+24, y), fill=color, width=3)
            draw.line((mx-40, y, mx-3, y), fill=color, width=3)
        for mark in result["detected"]:
            value = mark["y"]
            y, mx = iy + value - box[1], ix + round(axis.x(value)) - box[0]
            draw.line((mx+3, y, mx+36, y), fill=hit if value in auto_ok else extra, width=3)
        for interval in result["textures"]["organizer"]:
            y = iy + round(interval["bottom_y"]) - box[1]
            draw.line((ix + native.width-15, y, ix+native.width-1, y), fill=official, width=2)
        tx = x0+493
        draw.text((tx, 117), "Первая гипотеза на ручных интервалах", font=small, fill=navy)
        draw.text((tx, start_y), "Кроп растра      Легенда      Гипотеза", font=tiny, fill=gray)
        for n, row in enumerate(result["textures"]["manual"]):
            y = start_y + 38 + n*99
            draw.line((tx, y-6, x0+panel-10, y-6), fill="#e1e9e9")
            draw.text((tx, y), f"y {row['top_y']:g}–{row['bottom_y']:g}", font=tiny, fill=gray)
            cand = next(iter(row["candidates"]), None)
            if row["crops"]:
                crop = max(row["crops"], key=lambda c: c["symbols"])
                _swatch(canvas, sheet, crop["box"], (tx, y+21), (83, 40))
            if not cand:
                draw.text((tx+99, y+30), "Нет признаков", font=small, fill=gray)
                continue
            _swatch(canvas, legend, cand["legend_box"], (tx+92, y+21), (65, 40))
            additions = [m["id"] for m in cand["marker_hits"]]
            label = cand["title"] + (" + органика" if "plant" in additions else "")
            label += " + прослои алеврита" if "silt_interbeds" in additions else ""
            _wrap(draw, (tx+168, y+18), label, small, panel-503-168, navy)
            expected = row["expected"]
            if expected["base"] is None:
                text, color = "Ручная подпись неоднозначна", gray
            elif cand["base"] != expected["base"]:
                text, color = "Другая основная порода", extra
            elif expected["details"] is None:
                text, color = "Совпала основа, детали не оценены", gray
            elif set(cand["details"]) != set(expected["details"]):
                text, color = "Совпала только основа", miss
            else:
                text, color = "Совпало полное описание", hit
            draw.text((tx, y+68), text, font=tiny, fill=color)
    draw.line((18, footer_y-8, width-18, footer_y-8), fill="#c6d3d4")
    draw.text((18, footer_y+3), "Составные интервалы из таблицы организаторов", font=sub, fill=navy)
    for idx, (number, row) in enumerate(compounds):
        y = footer_y + 45 + idx*82
        expected = row["expected"]["label"]
        draw.text((18, y), f"{number}   y {row['top_y']:.1f}–{row['bottom_y']:.1f}   •   {expected}",
                  font=small, fill=navy)
        cand = next(iter(row["candidates"]), None)
        if row["crops"]:
            crop = max(row["crops"], key=lambda c: c["symbols"])
            _swatch(canvas, sheet, crop["box"], (18, y+25), (83, 34))
        if cand:
            _swatch(canvas, legend, cand["legend_box"], (114, y+25), (72, 34))
            details = [m["id"] for m in cand["marker_hits"]]
            suffix = (" + растительная органика" if "plant" in details else "")
            suffix += " + прослои алеврита" if "silt_interbeds" in details else ""
            draw.text((202, y+30), "Первая гипотеза   " + cand["title"] + suffix, font=small, fill=gray)
        else:
            draw.text((114, y+28), "Алгоритм воздержался", font=small, fill=gray)
    canvas.save(output)


def draw_axes(image: Image.Image, result: dict, path):
    preview = image.convert("RGB")
    draw = ImageDraw.Draw(preview)
    weight = max(2, preview.width//2000)
    font = _font(max(18, preview.width//190))
    disputed = {i for pair in result["shared_headers"] for i in pair}
    for i, well in enumerate(result["wells"]):
        x, y = well["collar"]
        color = "#006c79" if well["status"] == "measured" and i not in disputed else "#b65611"
        for word in well["evidence"].values():
            draw.rectangle(word["box"], outline=color, width=weight)
        if well["toe"] is not None:
            bx, by = well["toe"]
            draw.line((x, y, bx, by), fill=color, width=weight)
            draw.line((bx-4*weight, by, bx+4*weight, by), fill=color, width=2*weight)
        draw.text((x+4*weight, y), well["number"], fill=color, font=font, stroke_width=2, stroke_fill="white")
        if well["contacts"] is not None:
            axis = Axis(well["collar"], well["toe"], well["collar_m"], well["depth_m"])
            for contact in well["contacts"]:
                cy = contact["y"]
                cx = round(axis.x(cy))
                draw.line((cx-5*weight, cy, cx+5*weight, cy), fill="#a83c73", width=weight)
    preview.thumbnail((2800, 2000), Image.Resampling.LANCZOS)
    preview.save(path)
