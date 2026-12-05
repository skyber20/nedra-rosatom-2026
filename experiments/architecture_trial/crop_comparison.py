"""Freeze a paired field-crop diagnostic before any API responses; evaluate by opaque ID."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from well_processor.records import read_json, write_json
from well_processor.visual_reader import classify, id_legend, load_config

# Original interval index, visual reference, hand-selected x offsets and vertical fractions.
SAMPLE = [
    (
        "F1_p35_img1",
        3,
        [
            (3, "P1_01", -174, -54, 0.10, 0.9),
            (7, "P1_09", -215, -33, 0.10, 0.72),
            (8, "P1_10", -220, -45, 0.04, 0.5),
            (9, "P1_31", -200, -25, 0.02, 0.78),
        ],
    ),
    (
        "F1_p14_img1",
        1,
        [
            (4, "P1_01", -117, -23, 0.35, 0.88),
            (5, "P1_15", -235, -23, 0.05, 0.92),
            (8, "P1_12", -220, -22, 0.04, 0.91),
            (13, "P1_29", -220, -75, 0.03, 0.75),
        ],
    ),
    (
        "F2_p12_img1",
        1,
        [
            (2, "F2-01", -160, -15, 0.32, 0.94),
            (3, "F2-10", 68, 232, 0.12, 0.87),
            (8, "F2-13", 65, 226, 0.06, 0.86),
            (10, "F2-16", -230, -35, 0.05, 0.78),
        ],
    ),
    (
        "F2_p13_img2",
        1,
        [
            (4, "F2-01", -158, -18, 0.07, 0.94),
            (7, "F2-13", -205, -25, 0.03, 0.49),
            (11, "F2-16", 83, 195, 0.08, 0.86),
            (12, "F2-11", -195, -60, 0.10, 0.87),
        ],
    ),
    (
        "F3_p17_img1",
        3,
        [
            (1, "F3-01", -207, -27, 0.03, 0.84),
            (3, "F3-01", -208, -57, 0.08, 0.88),
            (4, "F3-10O", -246, -17, 0.08, 0.91),
            (11, "F3-28", -240, -39, 0.02, 0.95),
        ],
    ),
    (
        "F3_p24_img1",
        2,
        [
            (2, "F3-01", 62, 240, 0.11, 0.80),
            (3, "F3-08", -243, -34, 0.04, 0.83),
            (4, "F3-01", -213, -46, 0.08, 0.94),
            (5, "F3-06", -228, -37, 0.02, 0.95),
        ],
    ),
]


def freeze(old, output):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for case, wn, choices in SAMPLE:
        root = old / case
        req = read_json(root / "request/request.json")
        well = req["wells"][wn - 1]
        legend, codes = id_legend(root / "request", req["legend"])
        (output / (case + "-legend.png")).write_bytes(legend)
        ids = ["i%02d" % (j + 1) for j in range(len(choices))]
        boards = [
            Image.new("RGB", (548, 86 * len(choices)), "#f3f6f7") for _ in range(2)
        ]
        font = ImageFont.load_default(size=18)
        details = []
        with Image.open(root / "extraction/context/source.jpg") as raster:
            for j, (n, code, dx1, dx2, f1, f2) in enumerate(choices):
                interval = well["intervals"][n - 1]
                x = round(interval["texture_center_px"][0])
                roof, base = [
                    round(interval[k]["source_px"][1]) for k in ("top", "bottom")
                ]
                box = [
                    x + dx1,
                    round(roof + f1 * (base - roof)),
                    x + dx2,
                    round(roof + f2 * (base - roof)),
                ]
                assert code in codes and box[3] > box[1]
                batch = next(
                    b
                    for b in well["panels"]["batches"]
                    if interval["id"] in b["interval_ids"]
                )
                idx = batch["interval_ids"].index(interval["id"])
                with Image.open(root / "request" / batch["image"]) as archived:
                    original = archived.crop(
                        (89, 32 + 86 * idx, 572, 32 + 86 * (idx + 1))
                    )
                clean = raster.crop(box)
                factor = min(2, 78 / clean.height, 480 / clean.width)
                clean = clean.resize(
                    (
                        max(1, round(clean.width * factor)),
                        max(1, round(clean.height * factor)),
                    ),
                    Image.Resampling.NEAREST,
                )
                for board in boards:
                    ImageDraw.Draw(board).text(
                        (7, j * 86 + 12), ids[j], font=font, fill="#36515a"
                    )
                boards[0].paste(original, (60, j * 86))
                boards[1].paste(clean, (60, j * 86 + 3))
                details.append(
                    {
                        "id": ids[j],
                        "interval_id": interval["id"],
                        "expected": code,
                        "inside_crop_px": box,
                        "baseline_boxes_px": interval["texture_source_boxes_px"],
                    }
                )
        for board, variant in zip(boards, ("A", "B")):
            board.save(output / f"{case}-{variant}.png")
        files = [f"{case}-{s}.png" for s in ("legend", "A", "B")]
        records.append(
            {
                "case": case,
                "well": well["number"],
                "ids": ids,
                "codes": codes,
                "rows": details,
                "hashes": {
                    f: sha256((output / f).read_bytes()).hexdigest() for f in files
                },
            }
        )
    path = output / "frozen.json"
    if path.exists() and read_json(path) != records:
        raise ValueError("Замороженная выборка изменилась")
    write_json(path, records)


def evaluate(output, env):
    config = load_config(env)
    records = read_json(output / "frozen.json")
    jobs = [
        (r, variant)
        for n, r in enumerate(records)
        for variant in (("A", "B") if n % 2 == 0 else ("B", "A"))
    ]

    def run(job):
        r, variant = job
        case = r["case"]
        files = [f"{case}-{s}.png" for s in ("legend", variant)]
        images = [(output / f).read_bytes() for f in files]
        assert all(
            sha256(im).hexdigest() == r["hashes"][f] for im, f in zip(images, files)
        )
        path = output / f"{case}-{variant}.json"
        if path.exists():
            result = read_json(path)
            assert result["image_hashes"] == [r["hashes"][f] for f in files]
        else:
            result = classify(config, *images, r["ids"], r["codes"])
            write_json(path, result)
        print(case, variant, round(result["seconds"], 2), flush=True)
        return {(case, variant, row["id"]): row["code"] for row in result["rows"]}

    answers = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for response in pool.map(run, jobs):
            answers.update(response)
    paired = [
        {
            **row,
            "case": r["case"],
            **{v: answers[r["case"], v, row["id"]] for v in ("A", "B")},
        }
        for r in records
        for row in r["rows"]
    ]
    write_json(output / "comparison.json", paired)
    print(
        {v: sum(row[v] == row["expected"] for row in paired) for v in ("A", "B")},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--env", type=Path)
    a = p.parse_args()
    if a.env:
        evaluate(a.output, a.env)
    else:
        freeze(a.baseline, a.output)
