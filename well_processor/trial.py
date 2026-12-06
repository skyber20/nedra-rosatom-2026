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
DEFAULT_READER = "develop"


def prepare(source, root, folder, page, raster, expected, threads, *, live=False, reader=DEFAULT_READER,
            detector="unet", checkpoint=None, threshold=None, progress=None, catalog=None, device="auto"):
    from pypdf import PdfReader
    from .pipeline import process_upload
    from .contacts import trace_extraction
    from .develop import prepare_request, new_directory
    from .review_boards import boards

    root.mkdir(exist_ok=True, parents=True)
    t0 = time.time()
    start = time.perf_counter()
    requested_folder = folder
    requested_raster = raster
    if folder not in (0, *SERIES) or page < 1 or (raster is not None and raster < 1) or threads < 1:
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
        if raster is not None and raster > max(1, len(jpeg_keys)):
            raise ValueError("Номер растра выходит за границы выбранной страницы PDF.")
        key = jpeg_keys[raster - 1] if raster is not None and jpeg_keys else None
        digest = hashlib.sha256(objects[key].get_data()).hexdigest() if key else sha256(source)
    else:
        if raster not in (1, None):
            raise ValueError("У изображения один растр")
        raster = 1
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

    if progress:
        progress("sections", "Разделяем лист, ищем устья и читаем подписи.")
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
    from .legend_reference import known_series
    original_hash = read_json(root / "extraction/manifest.json")["source"]["sha256"]
    matched = known_series(original_hash, digest)
    if folder and matched and folder != matched:
        raise ValueError(f"Исходный растр соответствует печатной легенде папки {matched}")
    folder = folder or matched
    if progress:
        progress("scale", "Проверяем масштаб каждой панели.")
        progress("wells", "Устья привязаны к панелям.")
        progress("contacts", "Находим пересечения по осям скважин.")
    from .workflow import detector_weights
    checkpoint = checkpoint or detector_weights(detector)
    if detector != "cv" and not checkpoint.is_file():
        raise ValueError(f"Нет весов для {detector}: {checkpoint}")
    phase(
        "contacts",
        lambda: trace_extraction(
            root / "extraction",
            root / "traces",
            checkpoint,
            method={"nvidia": "segformer-b2", "unet": "unet", "cv": "cv"}[detector],
            threshold=threshold if threshold is not None else (
                .35 if detector != "cv" and checkpoint.resolve() == detector_weights(detector).resolve() else None),
            threads=threads,
            focused=live,
            device=device,
        ),
    )

    def panels():
        with new_directory(root / "request") as out:
            prepare_request(
                root / "extraction",
                root / "traces",
                out,
                legend_catalog=catalog or (LEGENDS / (SERIES[folder] + ".json") if folder else None),
                combined=not folder and not catalog, reader=reader if live else None, progress=progress,
            )

    if progress:
        progress("water", "Проверяем воду, забои и границы интервалов.")
    phase("panels", panels)
    if live:
        (root / "review").mkdir(exist_ok=True)
    else:
        phase("boards", lambda: boards(root / "request", root / "review"))
    write_json(
        root / "source.json",
        {
            "id": (f"{'F'+str(folder) if folder else source.stem}_p{page:02}" + (f"_img{raster}" if raster else "")
                   if is_pdf else source.stem if page == 1 else f"{source.stem}_p{page:02}"),
            "folder": folder,
            "requested_folder": requested_folder,
            "requested_raster": requested_raster,
            "reader": reader if live else "replay",
            "detector": detector,
            "device": device,
            "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
            "threshold": threshold,
            "catalog_sha256": sha256(catalog) if catalog else None,
            "page": page,
            "object_index": raster,
            "object": str(key) if key is not None else None,
            "sha256": digest,
            "file": source.name,
            "request_sha256": sha256(root / "request/request.json"),
        },
    )


def live_workbook(source, root, target, folder, page, raster, expected, threads, config, workers=4, *, canny_report=None,
                  detector="unet", checkpoint=None, threshold=None, progress=None, catalog=None, device="auto"):
    """Run the same observed raster-to-single-sheet path on a PDF member or a standalone image."""
    from concurrent.futures import ThreadPoolExecutor
    from .trial_export import export, timed_ore
    from .visual_reader import label_request

    if canny_report is not None and canny_report.resolve() == target.resolve():
        raise ValueError("Для отчёта Canny и для Excel нужны разные пути")
    reader = config.get("reader", DEFAULT_READER)
    options = dict(live=True, reader=reader, detector=detector, checkpoint=checkpoint, threshold=threshold,
                   progress=progress, catalog=catalog, device=device)
    if not (root / "source.json").exists():
        from .develop import new_directory
        if root.is_dir() and not any(root.iterdir()):
            # Support an existing empty destination without replacing its permissions.
            with TemporaryDirectory(dir=root) as work:
                staged = Path(work)/"prepared"
                prepare(source, staged, folder, page, raster, expected, threads, **options)
                for item in sorted(staged.iterdir(), key=lambda p: p.name == "source.json"):
                    item.rename(root/item.name)
        else:
            with new_directory(root) as staged:
                prepare(source, staged, folder, page, raster, expected, threads, **options)
    else:
        metadata = read_json(root / "source.json")
        original = read_json(root / "extraction/manifest.json")["source"]
        if ((metadata.get("requested_folder", metadata["folder"]), metadata["page"], metadata.get("requested_raster", metadata["object_index"])) != (folder, page, raster)
                or metadata.get("reader", reader) != reader or metadata.get("detector", "unet") != detector
                or metadata.get("device", "auto") != device
                or metadata.get("threshold") != threshold or metadata.get("catalog_sha256") != (sha256(catalog) if catalog else None)):
            raise ValueError("Каталог прогона относится к другому растру или серии")
        if sha256(source) != original["sha256"] or (expected and metadata["sha256"] != expected):
            raise ValueError("Исходный файл изменился")
        if "checkpoint_sha256" in metadata:
            from .workflow import detector_weights
            weights = checkpoint or detector_weights(detector)
            if metadata["checkpoint_sha256"] != (sha256(weights) if weights else None):
                raise ValueError("Сохранённые пересечения рассчитаны другими весами")
    if progress:
        progress("vlm", "Сопоставляем интервалы с печатными образцами.")
    prepared_ore = None
    if not (root / "labels.json").exists():
        with ThreadPoolExecutor(max_workers=1) as pool:
            ore_work = pool.submit(timed_ore, root)
            visual_start = time.perf_counter()
            if reader == "local":
                from .alternate_readers import label_local
                label_local(root / "request", root / "labels.json", root / "review")
            elif reader == "develop":
                from .alternate_readers import label_develop
                label_develop(root / "request", root / "labels.json", root / "review", config, workers)
            else:
                label_request(root / "request", root / "labels.json", config, workers=workers, audit=root / "review")
            visual_stop = time.perf_counter()
            assays, ore_start, ore_stop = ore_work.result()
            overlap = max(0.0, min(ore_stop, visual_stop) - max(ore_start, visual_start))
            prepared_ore = (assays, ore_stop - ore_start, overlap)
    elif read_json(root / "review/batches.json").get("provider") != config["VLM_MODEL"]:
        raise ValueError("Имеющиеся ответы относятся к другому визуальному читателю")
    if canny_report is not None:
        from .canny_lithology import write_report

        write_report(root / "request", root / "labels.json", canny_report)
    if progress:
        progress("excel", "Проверяем привязки и записываем один лист Excel.")
    runtime = {k:config[k] for k in ("node", "artifact_modules") if config.get(k)}
    return export(root, target, prepared_ore=prepared_ore, **runtime)


def single(args):
    from .visual_reader import load_config

    if args.output.exists():
        raise FileExistsError(args.output)
    config = load_config(args.env_file, offline=args.reader == "local")
    if args.reader != "auto":
        if config.get("reader") == "local" and args.reader != "local":
            raise ValueError("Для выбранного DeepSeek укажите --env-file или переменные VLM_*")
        config["reader"] = args.reader
    options = dict(canny_report=getattr(args, "canny_report", None), detector=args.detector,
                   checkpoint=args.checkpoint, device=args.device, threshold=args.threshold)
    if args.run_dir is not None:
        return live_workbook(args.input, args.run_dir, args.output, args.series, args.page,
                             args.raster, None, args.threads, config, args.workers, **options)
    with TemporaryDirectory() as work:
        return live_workbook(args.input, Path(work), args.output, args.series, args.page,
                             args.raster, None, args.threads, config, args.workers, **options)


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
        )
    else:
        replay(args.root, args.folder)


if __name__ == "__main__":
    main()
