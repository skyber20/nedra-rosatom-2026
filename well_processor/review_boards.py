"""Contact sheets for viewing the same hashed strips, adjacent patches and tall-interval retry as the VLM."""

from math import ceil
from PIL import Image, ImageDraw, ImageFont
from .records import read_json, sha256


def checked(root, path, digest):
    p = root / path
    if sha256(p) != digest:
        raise ValueError(f"Changed evidence: {path}")
    return Image.open(p).convert("RGB")


def boards(root, destination):
    req = read_json(root / "request.json")
    destination.mkdir(exist_ok=True, parents=True)
    cells = []
    font = ImageFont.load_default(size=13)
    title = ImageFont.load_default(size=15)
    for index, w in enumerate(req["wells"], 1):
        panels = w["panels"]
        left, top, right, bottom = panels["context_source_bbox_px"]
        padx = right - left
        with checked(root, panels["context"], panels["context_sha256"]) as ctx:
            for batch in panels["batches"]:
                patch = checked(root, batch["image"], batch["sha256"])
                strips = batch["interval_strips"]
                wide = checked(root, strips["image"], strips["sha256"])
                detail = batch.get("detail")
                det = checked(root, detail["image"], detail["sha256"]) if detail else None
                for i, key in enumerate(batch["interval_ids"]):
                    row = next(layer for layer in w["intervals"] if layer["id"] == key)
                    x, y = row["texture_center_px"]
                    roof, base = (row[k]["source_px"][1] for k in ("top", "bottom"))
                    cell = Image.new("RGB", (354, 68), "#f4f6f7")
                    d = ImageDraw.Draw(cell)
                    d.text((1, 1), f"{index}.{row['order']:02}", font=font, fill="#143b4b")
                    cy = panels["context_header_px"]
                    box = (
                        max(0, int(x - left) - 126),
                        max(cy, int(roof - top) + cy),
                        min(padx, int(x - left) + 126),
                        min(ctx.height, max(int(roof - top) + cy + 1, ceil(base - top) + cy)),
                    )
                    cut = ctx.crop(box)
                    cut.thumbnail((155, 61))
                    cell.paste(cut, (38, 3))
                    for j, px in enumerate((89, 329)):
                        tile = patch.crop((px, 32 + 86 * i + 4, px + 136, 32 + 86 * i + 72))
                        tile.thumbnail((77, 59))
                        cell.paste(tile, (196 + 77 * j, 3))
                    # Keep rare signs across the complete thickness available for the retry.
                    if det and key in detail["tiles_xyxy"]:
                        tx, ty, tx2, ty2 = detail["tiles_xyxy"][key]
                        side = det.crop((tx + 5, ty + 22, tx2 - 7, ty2 - 6))
                        side.thumbnail((153, 60))
                        cell.paste(side, (196, 3))
                    d.line((0, 67, 353, 67), fill="#b5c5c6")
                    cells.append((index, w["number"], row["order"], cell))
                wide.close()
                patch.close()
                if det:
                    det.close()
    cap = 15
    columns = 3
    files = []
    for offset in range(0, len(cells), cap * columns):
        block = cells[offset : offset + cap * columns]
        height = min(cap, len(block))
        page = Image.new("RGB", (354 * ceil(len(block) / cap), 26 + height * 68), "white")
        d = ImageDraw.Draw(page)
        d.text(
            (4, 4),
            "WELL INDEX . INTERVAL    |   continuous crop at shaft   |   left/right hatch",
            font=title,
            fill="#223d45",
        )
        for i, (_, _, _, cell) in enumerate(block):
            page.paste(cell, ((i // cap) * 354, 26 + (i % cap) * 68))
        dest = destination / f"board-{offset // (cap * columns) + 1:02}.jpg"
        page.save(dest, quality=94, subsampling=0)
        files.append(dest)
    return files
