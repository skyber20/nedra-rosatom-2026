"""Choose native rectangular hatch samples bounded by both traced contacts."""

from math import ceil, floor
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .records import sha256

BOARD_WIDTH = 552
ROW_HEIGHT = 91


def patch_cell(row, side, width, height):
    """Bounds of the actual hatch pixels on the board, excluding its labels and padding."""
    if side not in (0, 1) or width <= 0 or height <= 0:
        raise ValueError("Некорректные размеры или позиция фрагмента штриховки")
    scale = min(2.0, 238 / width, 80 / height)
    x, y = 58 + side * 246, row * ROW_HEIGHT + 4
    return x, y, x + max(1, round(width * scale)), y + max(1, round(height * scale))


def load_tracks(directory, part):
    if not part.get("trace_file"):
        return []
    with np.load(directory / part["trace_file"], allow_pickle=False) as archive:
        xy, bounds = archive["samples_xy_score"], archive["offsets"]
    return [xy[a:b, :2] for a, b in zip(bounds, bounds[1:])]


def contact_y(endpoint, xs, tracks, origin):
    x, y = endpoint["source_px"]
    index = endpoint.get("track")
    if index is None or index >= len(tracks) or not len(tracks[index]):
        return np.full(len(xs), y), np.abs(xs - x) <= (
            245
            if endpoint["status"] in {"collar", "detected_toe", "reviewed_toe"}
            else 80
        )
    track = tracks[index]
    tx, ty = track[:, 0] + origin[0], track[:, 1] + origin[1]
    predicted = y + np.interp(xs, tx, ty) - np.interp(x, tx, ty)
    near = np.searchsorted(tx, xs).clip(0, len(tx) - 1)
    dist = np.minimum(abs(tx[near] - xs), abs(tx[np.maximum(near - 1, 0)] - xs))
    return predicted, dist <= 18


def texture_score(pixels):
    rgb = np.asarray(pixels)
    low, high = rgb.min(2), rgb.max(2)
    ink = ((high < 182) & (high - low < 61)).astype("uint8")
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    h, w = ink.shape
    marks, edge, long = 0, 0, 0
    for x, y, dx, dy, area in stats[1:]:
        if area < 2:
            continue
        if dx > 0.80 * w or (dy > 0.88 * h and h > 30 and dy > 2.8 * dx):
            long += 1
        elif x <= 0 or y <= 0 or x + dx >= w or y + dy >= h:
            edge += 1
        elif 1 <= dx <= 68 and 1 <= dy <= 48:
            marks += 1
    pigment = ((high - low > 65) & (low < 155)).mean()
    return (
        min(marks, 10) * 1.8
        + min(edge, 2) * 0.10
        - min(long, 3) * 0.65
        - 4 * pigment
        + min(w * h, 8000) / 8000 * 0.4
    )


def pick_patches(image, part, well, interval, tracks):
    from experiments.well_contacts.extract import axis_x

    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    others = [
        (key, axis) for key, axis in part.get("sampling_axes", []) if key != well["id"]
    ]
    x, y = interval["texture_center_px"]
    depth_rows = [interval[k]["source_px"][1] - b for k in ("top", "bottom")]
    own_x = [interval[k]["source_px"][0] for k in ("top", "bottom")] + [x]
    left, right = a, c
    for _, axis in others:
        peers = [float(axis_x(axis, yy)) + a for yy in (*depth_rows, y - b)]
        if all(peer < xx for peer, xx in zip(peers, own_x)):
            left = max(
                left, ceil(max((peer + xx) / 2 for peer, xx in zip(peers, own_x)))
            )
        elif all(peer > xx for peer, xx in zip(peers, own_x)):
            right = min(
                right, floor(min((peer + xx) / 2 for peer, xx in zip(peers, own_x)))
            )
        else:
            # Crossing right at the interval prevents reliable ownership.
            return []
    picks = []
    for direction in (-1, 1):
        chosen = None
        for offset in (13, 57, 112):
            anchor = (
                round(min(own_x) - offset)
                if direction < 0
                else round(max(own_x) + offset)
            )
            for width in (72, 155, 205):
                x0, x1 = sorted((anchor, anchor + direction * width))
                x0, x1 = max(left, x0), min(right, x1)
                if x1 - x0 < 16:
                    continue
                xs = np.arange(x0, x1, 4)
                xs = np.append(xs, x1 - 1)
                upper, good1 = contact_y(interval["top"], xs, tracks, (a, b))
                lower, good2 = contact_y(interval["bottom"], xs, tracks, (a, b))
                if not (good1 & good2).all():
                    continue
                lo = max(b, ceil(float(upper.max()) + 1))
                hi = min(d, floor(float(lower.min()) - 1))
                if hi - lo < 3:
                    continue
                h = min(76, hi - lo)
                for yy in {
                    lo + (hi - lo - h) // 2,
                    lo + (hi - lo - h) // 4,
                    lo + 3 * (hi - lo - h) // 4,
                }:
                    bb = [x0, yy, x1, yy + h]
                    source = image.crop(
                        (x0 - a + ox, yy - b + oy, x1 - a + ox, yy + h - b + oy)
                    ).convert("RGB")
                    score = texture_score(source) - 0.002 * offset
                    if chosen is None or score > chosen[0]:
                        chosen = (score, bb, source)
        if chosen:
            picks.append(chosen)
    return picks


def make_board(image, part, well, batch, tracks, root, filename, *, mode="adaptive", gallery=None):
    from .interval_selector import VERSION, select_interval

    board = Image.new("RGB", (BOARD_WIDTH, len(batch) * ROW_HEIGHT), "#f3f6f7")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=17)
    a, b, _, _ = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    if mode not in ("bounded", "adaptive"):
        raise ValueError(f"Неизвестный режим выбора вырезок: {mode}")
    for n, interval in enumerate(batch):
        y = n * ROW_HEIGHT
        draw.text((8, y + 13), f"i{interval['order']:02}", font=font, fill="#36515a")
        if mode == "bounded":
            windows, report = select_interval(image, part, well, interval, tracks, gallery)
            interval["crop_selection"] = report
            boxes = [list(window.box) for window in windows]
            patches = [image.crop((l-a+ox, t-b+oy, r-a+ox, d-b+oy)).convert("RGB") for l, t, r, d in boxes]
        else:
            samples = pick_patches(image, part, well, interval, tracks)
            boxes = [box for _, box, _ in samples]
            patches = [sample for _, _, sample in samples]
            interval.pop("crop_selection", None)
        interval["adaptive_texture_boxes_px"] = boxes
        for j, patch in enumerate(patches):
            x0, y0, x1, y1 = patch_cell(n, j, *patch.size)
            board.paste(patch.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST), (x0, y0))
    board.save(root / filename, compress_level=2)
    descriptor = {"image": filename, "sha256": sha256(root / filename)}
    if mode == "bounded":
        descriptor["selector"] = VERSION
    return descriptor
