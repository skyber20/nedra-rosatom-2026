"""Пересобрать эталоны по catalog.csv после правки координат рамок."""
import csv
from pathlib import Path
from PIL import Image

root = Path(__file__).resolve().parent
with (root / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))

for source in sorted({row["source"] for row in rows}):
    with Image.open(root / source) as sheet:
        for row in rows:
            if row["source"] != source:
                continue
            left, top, right, bottom = (int(row[key]) for key in ("left", "top", "right", "bottom"))
            if not (0 <= left < right <= sheet.width and 0 <= top < bottom <= sheet.height):
                raise ValueError(f"За пределами легенды: {row['id']}")
            sample = sheet.crop((left, top, right, bottom))
            target = root / row["sample"]
            target.parent.mkdir(parents=True, exist_ok=True)
            sample.save(target)
