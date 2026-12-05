"""One synthetic-only capability check. No field images are read."""

import argparse
from io import BytesIO
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image, ImageDraw, ImageFont

from ..run import get_settings, write_json
from .client import PROMPT, choice_type, post


def example():
    crop = Image.new("RGB", (96, 64), "white")
    pen = ImageDraw.Draw(crop)
    for y in (12, 38):
        for x in (10, 48):
            pen.rectangle((x, y, x + 17, y + 13), outline="black", width=2)
    legend = Image.new("RGB", (208, 96), "white")
    pen = ImageDraw.Draw(legend)
    font = ImageFont.load_default(size=18)
    legend.paste(crop, (4, 28))
    for y in (40, 66):
        for x in (120, 160):
            pen.ellipse((x, y, x + 16, y + 13), outline="black", width=2)
    pen.text((5, 2), "A", fill="black", font=font)
    pen.text((114, 2), "B", fill="black", font=font)
    images = []
    for image in (crop, legend):
        buffer = BytesIO()
        image.save(buffer, "PNG")
        images.append(buffer.getvalue())
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.dir / "probe"
    directory.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    choice = choice_type(("A", "B"))
    target, legend = example()
    settings = get_settings(args.env_file)
    write_json(directory / "request.json", {
        "endpoint": "POST /v1/responses", "synthetic_only": True, "authorized_posts": 1,
        "model": settings.model, "temperature": 0, "reasoning": {"effort": "none"},
        "schema": choice.model_json_schema(), "strict": True, "prompt": PROMPT, "expected": "A",
    })
    for name, png in (("target", target), ("legend", legend)):
        with (directory / (name + ".png")).open("xb") as out:
            out.write(png)
    prep = perf_counter() - start
    with httpx.Client(timeout=settings.timeout_seconds, follow_redirects=False) as http:
        result = post(http, settings, choice, target, legend)
    result.update(preparation_s=prep, total_s=perf_counter()-start)
    write_json(directory / "result.json", result)
    print(result["http_status"], result["status"], round(result["elapsed_s"], 3))


if __name__ == "__main__":
    main()
