import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image

from geovlm.extraction.images import raster_from_bytes
from geovlm.local.auto_axes import extract_axes
from geovlm.local.overlay import draw_axes
from geovlm.local.shaft_evaluation import evaluate
from geovlm.storage import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description="Найти скважины, забои, глубины и отметки контактов на растровых разрезах")
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("runs/auto-axes"))
    parser.add_argument("--check", type=Path, help="Сверить результат с размеченными изображениями из JSON")
    args = parser.parse_args()
    fixtures = read_json(args.check) if args.check else {}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in args.images:
        started = perf_counter()
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        raster = raster_from_bytes(data)
        folder = args.output/f"{path.stem}-{digest[:8]}"
        folder.mkdir(exist_ok=True)
        with Image.open(BytesIO(raster.data)) as src:
            sheet = src.convert("RGB")
        result = extract_axes(sheet)
        result.update(image=str(path), sha256=digest)
        write_json(folder/"axes.json", result)
        draw_axes(sheet, result, folder/"overlay.png")
        counts = {"wells": len(result["wells"]), "measured": sum(w["status"] == "measured" for w in result["wells"]),
                  "shared_header_pairs": len(result["shared_headers"]),
                  "inference_s": result["inference_s"]}
        checks = {"status": "no_reference" if args.check else "not_requested"}
        if digest in fixtures:
            checks = evaluate(sheet, result, fixtures[digest], args.check.parent)
            checks["status"] = "scored"
            counts["checks"] = checks["summary"]
        counts["check_status"] = checks["status"]
        write_json(folder/"checks.json", checks)
        counts["case_s"] = perf_counter() - started
        summary[folder.name] = counts
        print(f"{path.name} — оси с масштабом {counts['measured']}/{counts['wells']}, {counts['inference_s']:.2f} с")
        if checks["status"] == "no_reference":
            print("  Для этого растра в указанном файле сверки нет разметки.")
    write_json(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
