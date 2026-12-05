from dataclasses import asdict
from itertools import combinations
from time import perf_counter

import numpy as np
from PIL import Image

from .boundaries import detect_contacts
from .labels import depth_label, header
from .ocr import Reader, vision_words
from .raster import Axis
from .shaft import collar_point, find_heads, find_toe


def shared_headers(wells):
    """Flag two wells claiming the same patch of paper, including across OCR crops."""
    boxes = [w["evidence"]["number"]["box"] for w in wells]
    pairs = []
    for (i, a), (j, b) in combinations(enumerate(boxes), 2):
        width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        larger = max((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
        if width*height > larger/2:
            pairs.append([i, j])
    return pairs


def extract_axes(image: Image.Image, reader: Reader = vision_words) -> dict:
    """Image-only inference. A missing measurement leaves the well uncalibrated."""
    start = perf_counter()
    if image.mode != "RGB":
        image = image.convert("RGB")
    gray = np.asarray(image.convert("L"))
    rgb = np.asarray(image)
    paper = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    heads = find_heads(gray)
    wells, unlabelled = [], []
    for head in heads:
        labels = header(image, head, reader)
        if labels is None:
            unlabelled.append([head.x, head.y])
            continue
        number, elevation = labels
        collar = collar_point(gray, head)
        toe = find_toe(paper, head)
        well = {"number": number.text, "collar": collar, "collar_m": elevation.value, "toe": toe,
                "depth_m": None, "metres_per_pixel": None, "contacts": None,
                "evidence": {"number": asdict(number), "collar_m": asdict(elevation)}}
        wells.append(well)
        if toe is None:
            well["status"] = "toe_unresolved"
            continue
        depth, issue, readings = depth_label(image, toe, head.height, reader)
        well["depth_readings"] = readings
        if issue:
            well["status"] = issue
            continue
        axis = Axis(collar, toe, elevation.value, depth.value)
        well.update(depth_m=depth.value, metres_per_pixel=axis.metres_per_pixel,
                    contacts=detect_contacts(image, axis), status="measured")
        well["evidence"]["depth_m"] = asdict(depth)
    return {"size": image.size, "wells": wells, "shared_headers": shared_headers(wells),
            "unlabelled_candidates": unlabelled,
            "inference_s": perf_counter()-start}
