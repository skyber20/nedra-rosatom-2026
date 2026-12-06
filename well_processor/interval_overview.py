"""Build one colour view of each shaft interval in native panel coordinates."""

from functools import lru_cache
from math import ceil, floor

from PIL import Image, ImageDraw, ImageFont

from experiments.well_contacts.extract import axis_x
from .records import sha256


@lru_cache(maxsize=1)
def marker_font():
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, 16)
        except OSError:
            continue
    return ImageFont.load_default(size=16)


def overview_box(part, well_id, interval):
    a, b, c, d = part["source_bbox_px"]
    top, base = (interval[k]["source_px"] for k in ("top", "bottom"))
    mid = interval["texture_center_px"]
    centers = (top, mid, base)
    left = max(a, floor(min(p[0] for p in centers) - 244))
    right = min(c, ceil(max(p[0] for p in centers) + 245))
    for key, axis in part.get("sampling_axes", ()):
        if key == well_id:
            continue
        neighbors = [float(axis_x(axis, y-b))+a for _, y in centers]
        if all(n < x for n, (x, _) in zip(neighbors, centers)):
            left = max(left, ceil(max((n+x)/2 for n, (x, _) in zip(neighbors, centers))))
        elif all(n > x for n, (x, _) in zip(neighbors, centers)):
            right = min(right, floor(min((n+x)/2 for n, (x, _) in zip(neighbors, centers))))
    # Even where axes converge, both measured endpoints must remain on the card.
    left = min(left, floor(min(p[0] for p in centers)))
    right = max(right, ceil(max(p[0] for p in centers))+1)
    pad = max(32, min(64, round((base[1]-top[1])*.20)))
    return left, max(b, floor(top[1])-pad), right, min(d, ceil(base[1])+pad+1)


def interval_card(image, part, well_id, interval):
    box = overview_box(part, well_id, interval)
    a, b = part["source_bbox_px"][:2]
    ox, oy = part["image_origin_px"]
    l, t, r, bottom = box
    native = image.crop((l-a+ox, t-b+oy, r-a+ox, bottom-b+oy)).convert("RGB")
    # A tall interval should keep its symbols legible without distorting the shaft.
    factor = min(1.16, 548/native.width, 500/native.height)
    width, height = max(1, round(native.width*factor)), max(1, round(native.height*factor))
    sw, sh = width/native.width, height/native.height
    card = Image.new("RGB", (602, height+34), "white")
    x0, y0 = (card.width-width)//2, 22
    card.paste(native.resize((width, height), Image.Resampling.LANCZOS), (x0, y0))
    pen = ImageDraw.Draw(card)
    font = marker_font()
    pen.text((7, 1), interval["id"].rsplit(":", 1)[1], font=font, fill="#223740")
    for end, letter, side in (("top", "А", -1), ("bottom", "Б", 1)):
        x, y = interval[end]["source_px"]
        x, y = x0+round((x-l)*sw), y0+round((y-t)*sh)
        tx, ty = x+side*13, y+side*8
        pen.line([(tx, ty), (x+side*2, y)], fill="#6b2b9c", width=2)
        pen.text((tx+side*3, ty), letter, font=font, anchor="rm" if side < 0 else "lm",
                 fill="#6b2b9c", stroke_width=1, stroke_fill="white")
    return card, box


def overview_panels(image, part, well, root, batch_size=4):
    batches = []
    stem = well["id"].replace(":", "-")
    for start in range(0, len(well["intervals"]), batch_size):
        intervals = well["intervals"][start:start+batch_size]
        cards = []
        for interval in intervals:
            card, box = interval_card(image, part, well["id"], interval)
            interval["overview_source_bbox_px"] = list(box)
            cards.append(card)
        board = Image.new("RGB", (cards[0].width, sum(c.height for c in cards)), "white")
        y = 0
        for card in cards:
            board.paste(card, (0, y))
            y += card.height
        name = f"panels/{stem}-overview-{start//batch_size+1:02}.png"
        board.save(root/name, compress_level=2)
        batches.append({"image": name, "sha256": sha256(root/name), "overview": True,
                        "interval_ids": [i["id"] for i in intervals]})
    return {"batches": batches}
