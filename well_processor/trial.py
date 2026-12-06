"""Run the raster pipeline and replay a visual reader's batch answers through develop validation."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from .records import read_json, sha256, write_json


LEGENDS = Path(__file__).with_name("develop_assets") / "legends"
SERIES = {1: "folder1-page9", 2: "folder2-page24", 3: "folder3-page1"}


def prepare(source, root, folder, page, raster, expected, threads, *, live=False, crop_mode="adaptive"):
    from pypdf import PdfReader
    from .pipeline import process_upload
    from .contacts import trace_extraction
    from .develop import prepare_request, new_directory
    from .review_boards import boards

    root.mkdir(exist_ok=True, parents=True)
    t0 = time.time()
    start = time.perf_counter()
    if folder not in SERIES or page < 1 or raster < 1:
        raise ValueError("Укажите существующую серию, страницу и растр (нумерация с 1)")
    with source.open("rb") as stream:
        is_pdf = b"%PDF-" in stream.read(1024)
    if is_pdf:
        pdf = PdfReader(source)
        if pdf.is_encrypted or page > len(pdf.pages):
            raise ValueError("Выберите существующую страницу незашифрованного PDF.")
        resources = pdf.pages[page - 1].get("/Resources")
        objects = resources.get_object().get("/XObject") if resources else None
        objects = objects.get_object() if objects else {}
        jpeg_keys = [key for key in objects if objects[key].get("/Subtype") == "/Image"
                     and "/DCTDecode" in objects[key].get("/Filter", [])]
        if raster > max(1, len(jpeg_keys)):
            raise ValueError("Номер растра выходит за границы выбранной страницы PDF.")
        key = jpeg_keys[raster - 1] if jpeg_keys else None
        digest = hashlib.sha256(objects[key].get_data()).hexdigest() if key else sha256(source)
    else:
        if raster != 1:
            raise ValueError("У изображения один растр")
        key = None
        digest = sha256(source)
    if expected and digest != expected:
        raise ValueError(f"Unexpected raster: {digest}")
    seconds = {"started": t0, "source": time.perf_counter() - start}
    write_json(root / "times.json", seconds)

    def phase(name, fn):
        start = time.perf_counter()
        fn()
        seconds[name] = time.perf_counter() - start
        write_json(root / "times.json", seconds)

    phase(
        "extract",
        lambda: process_upload(
            source,
            root / "extraction",
            page=page,
            pdf_image=key,
            include_wells=False,
            read_well_marks=True,
        ),
    )
    if is_pdf:
        series_by_hash = {read_json(LEGENDS / (stem + ".json"))["source"]["source_sha256"]: n
                          for n, stem in SERIES.items()}
        original_hash = read_json(root / "extraction/manifest.json")["source"]["sha256"]
        if original_hash in series_by_hash and folder != series_by_hash[original_hash]:
            raise ValueError(f"Исходный PDF соответствует печатной легенде папки {series_by_hash[original_hash]}")
    phase(
        "contacts",
        lambda: trace_extraction(
            root / "extraction",
            root / "traces",
            Path(__file__).resolve().parents[1] / "weights/unet.pt",
            threshold=0.35,
            threads=threads,
        ),
    )

    def panels():
        with new_directory(root / "request") as out:
            prepare_request(
                root / "extraction",
                root / "traces",
                out,
                legend_catalog=LEGENDS / (SERIES[folder] + ".json"),
                crop_mode=crop_mode,
            )

    phase("panels", panels)
    if live:
        (root / "review").mkdir(exist_ok=True)
    else:
        phase("boards", lambda: boards(root / "request", root / "review"))
    write_json(
        root / "source.json",
        {
            "id": f"F{folder}_p{page:02}_img{raster}" if is_pdf else source.stem,
            "folder": folder,
            "page": page,
            "object_index": raster,
            "object": str(key) if key is not None else None,
            "sha256": digest,
            "file": source.name,
            "request_sha256": sha256(root / "request/request.json"),
            "crop_mode": crop_mode,
        },
    )


def live_workbook(source, root, target, folder, page, raster, expected, threads, config, workers=3, *,
                  canny_report=None, crop_mode="adaptive"):
    """Run the same observed raster-to-single-sheet path on a PDF member or a standalone image."""
    from .trial_export import export
    from .visual_reader import label_request

    if canny_report is not None and canny_report.resolve() == target.resolve():
        raise ValueError("Для отчёта Canny и для Excel нужны разные пути")
    if not (root / "source.json").exists():
        prepare(source, root, folder, page, raster, expected, threads, live=True, crop_mode=crop_mode)
    else:
        metadata = read_json(root / "source.json")
        if metadata.get("crop_mode", "adaptive") != crop_mode:
            raise ValueError("Сохранённые вырезки подготовлены в другом режиме")
        original = read_json(root / "extraction/manifest.json")["source"]
        if (metadata["folder"], metadata["page"], metadata["object_index"]) != (folder, page, raster):
            raise ValueError("Каталог прогона относится к другому растру или серии")
        if sha256(source) != original["sha256"] or (expected and metadata["sha256"] != expected):
            raise ValueError("Исходный файл изменился")
    if not (root / "labels.json").exists():
        label_request(root / "request", root / "labels.json", config, workers=workers, audit=root / "review")
    elif read_json(root / "review/batches.json").get("provider") != config["VLM_MODEL"]:
        raise ValueError("Имеющиеся ответы относятся к другому визуальному читателю")
    if canny_report is not None:
        from .canny_lithology import write_report

        write_report(root / "request", root / "labels.json", canny_report)
    return export(root, target)


def single(args):
    from .visual_reader import load_config

    if args.output.exists():
        raise FileExistsError(args.output)
    config = load_config(args.env_file)
    if args.run_dir is not None:
        return live_workbook(args.input, args.run_dir, args.output, args.series, args.page,
                             args.raster, None, args.threads, config, args.workers, canny_report=getattr(args, "canny_report", None),
                             crop_mode=getattr(args, "crop_mode", "adaptive"))
    with TemporaryDirectory() as work:
        return live_workbook(args.input, Path(work), args.output, args.series, args.page,
                             args.raster, None, args.threads, config, args.workers, canny_report=getattr(args, "canny_report", None),
                             crop_mode=getattr(args, "crop_mode", "adaptive"))


def match_token(token, folder):
    flag = token.endswith("~")
    token = token.rstrip("~")
    if token in ("?", "!"):
        return None, flag or token == "!", token == "!"
    if folder == 1:
        code = f"P1_{int(token.split('.')[0]):02}" + (
            ("." + token.split(".")[1]) if "." in token else ""
        )
    else:
        m = re.fullmatch(r"(\d+)([A-Z]*)", token)
        code = f"F{folder}-{int(m[1]):02}{m[2]}" if m else f"F{folder}-{token}"
    return code, flag, False


def replay(root, folder):
    from .legend_vlm import label

    req = read_json(root / "request/request.json")
    review = root / "review"
    answers = (review / "answers.txt").read_text().splitlines()
    answers = [a for a in answers if a.strip()]
    expected = [w for w in req["wells"] if w["intervals"]]
    if len(answers) != len(expected):
        raise ValueError(f"{len(answers)} answer rows for {len(expected)} wells")
    inputs = {}
    entries = {e["code"]: e for e in req["legend"]["entries"]}
    for w, line in zip(expected, answers, strict=True):
        for i, token in zip(w["intervals"], line.split(), strict=True):
            code, flag, mixed = match_token(token, folder)
            if code and code not in entries:
                raise ValueError(f"{i['id']}: {code}")
            if mixed:
                why = "По высоте интервала видны разные фактуры, требуется проверить границу."
            elif code:
                why = (
                    "Визуальное совпадение с образцом "
                    + code
                    + ". "
                    + entries[code]["pattern"]
                )
            else:
                why = "На фрагменте недостаточно различимых признаков для выбора одного кода."
            if flag and not mixed:
                why += " Техническая линия, край интервала или выход за ствол требуют проверки."
            inputs[i["id"]] = {
                "interval_id": i["id"],
                "code": code,
                "evidence": why,
                "geometry_review": flag,
                "mixed_lithology": mixed,
            }
    calls = []
    detail_path = review / "full-height.json"
    detail_answers = {}
    if detail_path.exists():
        detail = read_json(detail_path)
        if detail["request_sha256"] != sha256(root / "request/request.json"):
            raise ValueError("Повторное чтение относится к другому запросу")
        detail_answers = {row["interval_id"]: row for row in detail["labels"]}
        if len(detail_answers) != len(detail["labels"]):
            raise ValueError("Повторяющийся ID в ответах по полной высоте")

    def chat(endpoint, model, key, content, timeout, **kwargs):
        prompt = content[0]["text"]
        ids = json.JSONDecoder().raw_decode(prompt.rsplit("\nID: ", 1)[1])[0]
        retry = len(content) == 3
        calls.append(
            {
                "ids": ids,
                "retry": retry,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "images_sha256": [
                    hashlib.sha256(el["image_url"]["url"].encode()).hexdigest()
                    for el in content[1:]
                ],
            }
        )
        rows = [detail_answers.get(k, inputs[k]) if retry else inputs[k] for k in ids]
        return {"labels": [row.copy() for row in rows]}

    with TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / "labels.json"
        label(
            SimpleNamespace(
                request=root / "request",
                output=output,
                model="Codex — визуальная разметка",
                endpoint="https://offline.invalid/v1",
                timeout=1,
            ),
            chat=chat,
        )
        pending = {key for call in calls if call["retry"] for key in call["ids"]}
        if detail_path.exists() and set(detail_answers) != pending:
            raise ValueError(
                "Ответы по полной высоте не совпали с запрошенными интервалами"
            )
        output.replace(root / "labels.json")
    write_json(
        review / "batches.json",
        {
            "request_sha256": sha256(root / "request/request.json"),
            "answers_sha256": sha256(review / "answers.txt"),
            "full_height_sha256": sha256(detail_path) if detail_path.exists() else None,
            "calls": calls,
        },
    )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("source", type=Path)
    a.add_argument("root", type=Path)
    a.add_argument("folder", type=int)
    a.add_argument("page", type=int)
    a.add_argument("raster", type=int)
    a.add_argument("--sha256")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--crop-mode", choices=("adaptive", "bounded"), default="adaptive")
    b = sub.add_parser("replay")
    b.add_argument("root", type=Path)
    b.add_argument("folder", type=int)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(
            args.source,
            args.root,
            args.folder,
            args.page,
            args.raster,
            args.sha256,
            args.threads,
            crop_mode=args.crop_mode,
        )
    else:
        replay(args.root, args.folder)


if __name__ == "__main__":
    main()
