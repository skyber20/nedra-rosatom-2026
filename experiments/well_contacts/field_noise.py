"""Drawing decorations inspired by the viewed real scans, never contact truth.

All randomness belongs to this renderer. It cannot move a geological boundary
or a shaft. In particular, a log excursion across a contact is still a log.
"""
from __future__ import annotations

import numpy as np
from PIL import ImageDraw

from experiments.synthetic_contacts.generate import font


def decorate(image, geometry, seed, ss=3, enabled=True):
    rng = np.random.default_rng(seed)
    draw = ImageDraw.Draw(image)
    w, h = geometry["width"], geometry["height"]
    records = {"seed": int(seed), "enabled": enabled, "datums": [], "logs": [], "water_levels": []}

    def line(path, color, width):
        if enabled:
            pts = [((float(x)+.5)*ss-.5, (float(y)+.5)*ss-.5) for x, y in path]
            draw.line(pts, fill=color, width=max(1, round(width*ss)), joint="curve")

    def text(x, y, value, color, size=11):
        if enabled:
            draw.text(((x+.5)*ss-.5, (y+.5)*ss-.5), value, font=font(round(size*ss)), fill=color)

    # Unlike contacts, these lines traverse unchanged hatch patterns. Their
    # labels may be outside a well strip, as in the real documents.
    for i in range(int(rng.integers(1, 5))):
        y = float(rng.uniform(.24, .9)*h)
        slope = float(rng.uniform(-.006, .006))
        cyan = bool(rng.random() < .3)
        color = (0, int(rng.integers(130, 170)), int(rng.integers(175, 205))) if cyan else (int(rng.integers(55, 165)),)*3
        width = float(rng.uniform(1.2, 2.8) if cyan else rng.uniform(.4, 1.15))
        path = [[0., y], [float(w-1), y+slope*(w-1)]]
        line(path, color, width)
        if cyan:
            for x in np.arange(rng.uniform(0, 25), w, rng.uniform(23, 55)):
                yy = y+slope*x
                line([(x, yy), (x, yy-4)], color, width+1)
        else:
            text(w-92, path[-1][1]-16, f"Гор.{1200-i*100}м", color)
        records["datums"].append({"points": path, "width_px": width, "color": list(color),
                                   "role": "cyan_annotation" if cyan else "elevation_datum",
                                   "is_contact": False})

    for well_index, well in enumerate(geometry["wells"]):
        x, top, bottom = well["x"], well["top"], well["bottom"]
        # Dense curves touch or cross the shaft and can cover a true contact.
        # Most strokes remain subpixel-width; density comes from their path.
        spacing = float(rng.uniform(.28, .65))
        ys = np.arange(top+2, bottom-2, spacing)
        amplitude = float(rng.uniform(3, 12))
        baseline = float(rng.uniform(-1.5, 4))
        side = -1 if rng.random() < .12 else 1
        bursts = np.zeros_like(ys)
        burst_info = []
        for _ in range(int(rng.integers(2, 6))):
            centre = float(rng.uniform(top+15, bottom-15))
            spread = float(rng.uniform(1.5, 13))
            peak = float(rng.uniform(12, 65))
            bursts += peak*np.exp(-.5*((ys-centre)/spread)**2)
            burst_info.append([centre, spread, peak])
        magnitudes = np.abs(rng.normal(size=len(ys)))
        xs = x+side*(baseline+amplitude*magnitudes+bursts*(.3+.7*magnitudes))
        xs = np.clip(xs, x-100, x+100)
        color = (int(rng.integers(25, 120)),)*3
        width = float(rng.uniform(.4, .85))
        line(np.column_stack((xs, ys)), color, width)
        colored = bool(rng.random() < .6)
        if colored:
            cy = np.arange(top+(bottom-top)*rng.uniform(.45, .7), bottom-2, rng.uniform(.5, 1.2))
            cx = x+6+np.abs(rng.normal(0, rng.uniform(8, 26), len(cy)))
            cx += 18*(1+np.sin(cy/rng.uniform(4, 15)))
            line(np.column_stack((cx, cy)), (20, int(rng.integers(135, 185)), 65), rng.uniform(.4, .8))
        records["logs"].append({"well_index": well_index, "sample_spacing_px": spacing,
                                 "baseline_offset_px": baseline, "side": side,
                                 "amplitude_px": amplitude, "bursts_y_sigma_peak": burst_info,
                                 "width_px": width, "color": list(color), "colored_curve": colored,
                                 "is_contact": False})
        level = float(rng.uniform(top+20, min(bottom-15, top+(bottom-top)*.65)))
        water_color = (0, 145, 190)
        sign = int(rng.choice([-1, 1]))
        a, b = x+sign*8, x+sign*43
        line([(a, level), (b, level)], water_color, .7)
        xx = x+sign*23
        line([(xx, level-19), (xx, level-2)], water_color, .8)
        line([(xx-4, level-9), (xx, level-2), (xx+4, level-9), (xx-4, level-9)], water_color, 1.2)
        text(min(a, b), level-34, f"{rng.uniform(5, 98):.1f}", water_color)
        records["water_levels"].append({"well_index": well_index, "points": [[a, level], [b, level]],
                                        "is_contact": False})
    return records
