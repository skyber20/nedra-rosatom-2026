"""Validate saved single-sheet workbooks against inference records and the independent well inventory."""

import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import shutil
from statistics import median, mean
from zipfile import ZipFile, ZIP_DEFLATED

from openpyxl import load_workbook
from well_processor.records import read_json, write_json, sha256
from .score_control import score


LEVELS = ["Лёгкий", "Средний", "Сложный", "Крайне сложный"]
PHASES = [
    "source",
    "ocr",
    "geometry",
    "contacts",
    "panels",
    "boards",
    "visual",
    "validate",
    "ore",
    "xlsx",
    "active_total",
    "wall_to_xlsx",
    "wall_to_publication",
]
PHASE_NAMES = [
    "Чтение и хеш растра",
    "OCR устьев, шкал и глубин",
    "Геометрия, разделение и калибровка без OCR",
    "U-Net и трассировка",
    "Нарезка интервалов",
    "Подготовка просмотра",
    "Визуальное чтение Codex",
    "Проверка и привязка кодов",
    "Чтение оруднения",
    "Запись Excel",
    "Сумма этапов",
    "До первой полной записи текущей версии XLSX, с ожиданием",
    "До публикации файла с замерами, с ожиданием",
]


def same(x, y):
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return abs(x - y) < 1e-6
    return x == y


def checked(case, runs, out, census, template_header, *, audit_dir=None):
    photo_id = case["id"]
    root = runs / photo_id
    req = read_json(root / "request/request.json")
    pred = read_json(root / "labels.json")
    src = read_json(root / "source.json")
    times = read_json(root / "times.json")
    times["geometry"] = times["extract"] - times["ocr"]
    log = root / "prepare.log"
    if log.exists():
        launch = getattr(log.stat(), "st_birthtime", None)
        if launch is not None:
            times["python_startup"] = times["started"] - launch
    target = out / "excel" / (photo_id + ".xlsx")
    raw = root / "extraction/context/source.jpg"
    assert src["sha256"] == sha256(raw) == case["rawhash"]
    assert req["legend"]["file"] == src["file"]
    assert (
        sha256(root / "request/request.json")
        == pred["request_sha256"]
        == src["request_sha256"]
    )
    book = load_workbook(target, read_only=True, data_only=True)
    assert book.sheetnames == ["Sheet1"]
    ws = book.active
    rows = list(ws.values)
    header = rows[0]
    assert header[: len(template_header)] == template_header
    pos = {name: i for i, name in enumerate(header) if name}
    data = rows[1:]
    assert len(data) == max(1, len(req["wells"]))
    assert all(
        all(
            value not in ("#REF!", "#VALUE!", "#N/A", "#DIV/0!", "#NUM!")
            for value in row
        )
        for row in rows
    )
    codebook = {e["code"]: e["name"] for e in req["legend"]["entries"]}
    labels = {x["interval_id"]: x for x in pred["labels"]}
    all_ids = [w["number"] for w in req["wells"]]
    fits = 0
    for w, row in zip(req["wells"], data):
        assert (
            str(row[0] or "") == w["number"]
            and same(row[1], w["collar"]["elevation_m"])
            and same(row[2], w["water_m"])
        )
        assert row[pos["Часть"]] == int(w["part_id"].split(":p")[-1])
        assert row[pos["Разрез"]] == w["part_id"].split(":p")[0]
        for k, it in enumerate(w["intervals"], 1):
            v = labels[it["id"]]
            name = codebook.get(v["code"])
            assert name == v["name"] == row[pos[f"Описание слоя {k}"]]
            assert same(
                row[pos[f"Абсолютная отметка подошвы слоя {k}"]],
                it["bottom"]["elevation_m"],
            )
            fits += bool(name)
    for row in data:
        assert row[pos["ID фото"]] == photo_id and row[pos["Страница"]] == int(
            case["page"]
        )
        assert same(row[pos["Сумма этапов, с"]], times["active_total"])
        assert same(row[pos["Запись Excel, с"]], times["xlsx"])
    book.close()
    groups = census[photo_id]
    manual = Counter(x for g in groups for x in g)
    machine = Counter(n for n in all_ids if n)
    overlap = manual & machine
    blank = all_ids.count("")
    missing = list((manual - machine).elements())
    extra = list((machine - manual).elements())
    batches = read_json(root / "review/batches.json")["calls"]
    ores = read_json(root / "ore-observations.json")
    detail_file = root / "review/full-height.json"
    detail = read_json(detail_file)["labels"] if detail_file.exists() else []
    sec = {p["section_id"] for p in req["parts"]}
    wg = defaultdict(list)
    for w in req["wells"]:
        wg[w["part_id"]].append(w["number"])
    grouping = sorted(sorted(g) for g in groups) == sorted(
        sorted(g) for g in wg.values()
    )
    shutil.copyfile(raw, out / "photos" / (photo_id + ".jpg"))
    shutil.copyfile(
        (audit_dir or runs / "audit")
        / (
            "F3-p09-headers.jpg"
            if photo_id == "F3_p09_img1"
            else photo_id + "-heads.jpg"
        ),
        out / "audit" / (photo_id + ".jpg"),
    )
    return dict(
        id=photo_id,
        difficulty=LEVELS[int(case["difficulty"]) - 1],
        source=src,
        sections=len(sec),
        parts=len(req["parts"]),
        visual_groups=len(groups),
        exact_groups=grouping,
        detected_rows=len(all_ids),
        printed_wells=manual.total(),
        exact_ids=overlap.total(),
        missing_ids=missing,
        unmatched_ids=extra,
        unreadable_ids=blank,
        group_ids=wg,
        manual_ids=groups,
        intervals=len(labels),
        named=fits,
        unresolved=len(labels) - fits,
        geometry_flags=sum(bool(v.get("geometry_review")) for v in labels.values()),
        metres=sum(
            i["bottom"]["elevation_m"] is not None
            for w in req["wells"]
            for i in w["intervals"]
        ),
        toes=sum(w["toe"] is not None for w in req["wells"]),
        waters=sum(w["water_m"] is not None for w in req["wells"]),
        holes_with_ore=sum(bool(v) for v in ores.values()),
        primary_batches=sum(not c["retry"] for c in batches),
        retry_batches=sum(c["retry"] for c in batches),
        full_height_labels=detail,
        times=times,
        book_sha256=sha256(target),
    )


def html_report(out, records, control, selection):
    esc = html.escape
    tot = lambda key: sum(r[key] for r in records)
    secs = [r["times"]["active_total"] for r in records]
    lt = sum(v < 30 for v in secs)
    grouped = [r for r in records if r["visual_groups"] > 1]
    clean_groups = sum(r["exact_groups"] for r in grouped)
    detail = [row for r in records for row in r["full_height_labels"]]
    refined = sum("visual_refinement" in r["times"] for r in records)
    t = control
    pages = [
        '<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Проверка распознавания геологических разрезов</title><style>body{font:16px/1.5 system-ui;color:#192f37;margin:2.5rem auto;padding:0 20px;max-width:1450px}h1,h2{line-height:1.15}a{color:#075b79}table{border-collapse:collapse;font-size:14px;width:100%}td,th{border-bottom:1px solid #cad7db;text-align:left;padding:.45rem;vertical-align:top}th{background:#e8f0f2}small{color:#465e64}details{margin:.75rem 0}code{font-size:.92em}.scroll{overflow:auto} .big{font-size:1.1em}</style><h1>Геологический разрез: 15 новых сканов</h1>',
        f'<p class="big">На исходных чертежах вручную прочитано <b>{tot("printed_wells")}</b> устьев. В готовых книгах точно совпало <b>{tot("exact_ids")}</b> номеров. Распознано {tot("named")} названий на {tot("intervals")} предложенных интервалах. Эти названия оценивают полноту заполнения. Правильность на новых листах можно установить только по эталонной послойной разметке.</p>',
        f"<p>Контрольный чертёж F3_p18_img1 проверен отдельно по предоставленному «Разрез_1.xlsx». Совпали {t['found_ids']} из {t['gold_wells']} ID, {t['collars_exact']} отметок устья и {t['water_exact']} отметок воды. {t['exact_names']} из {t['gold_named_slots']} названий совпали дословно в той же скважине и позиции слоя. RMSE {t['rmse_m']:.2f} м на {t['matched_numeric_slots']} заполненных парах подошв. Пустые пары в RMSE не входят. Официальное правило сведения штрафов в единый балл не предоставлено.</p>",
        f'<p>Медиана суммы измеренных этапов {median(secs):.1f} с, среднее {mean(secs):.1f} с. Менее 30 с уложились {lt} из 15. Подробные времена каждого файла записаны в том же листе справа от исходных 41 столбца. Столбцы после метаданных сохраняют все интервалы сверх 18. <a href="timings.csv">Скачать замеры всех этапов</a>.</p>',
        '<h2>Файлы и проверка устьев</h2><div class="scroll"><table><tr><th>Источник</th><th>Сложность</th><th>Excel и фото</th><th>Панелей вручную / частей программы</th><th>Точных ID / видно на фото</th><th>Строк Excel</th><th>Тип определён / интервалов</th><th>Сумма этапов, с</th><th>До XLSX с ожиданием, с</th></tr>',
    ]
    for r in records:
        k = r["id"]
        p = r["source"]
        pages.append(
            f'<tr><td><b>{k}</b><br><small>{esc(p["file"])}, с. {p["page"]}, {esc(p["object"])}</small></td><td>{r["difficulty"]}</td><td><a href="excel/{k}.xlsx">Excel</a> · <a href="photos/{k}.jpg">Фото</a> · <a href="audit/{k}.jpg">Устья крупно</a></td><td>{r["visual_groups"]} / {r["parts"]}</td><td>{r["exact_ids"]} / {r["printed_wells"]}</td><td>{r["detected_rows"]}</td><td>{r["named"]} / {r["intervals"]}</td><td>{r["times"]["active_total"]:.1f}</td><td>{r["times"]["wall_to_xlsx"]:.1f}</td></tr>'
        )
    pages += ["</table></div><h2>Расхождения в номерах</h2><ul>"]
    for r in records:
        if r["missing_ids"] or r["unmatched_ids"] or r["unreadable_ids"]:
            changes = []
            if r["missing_ids"]:
                changes.append(
                    "не найдены с точным номером " + ", ".join(r["missing_ids"])
                )
            if r["unmatched_ids"]:
                changes.append("в Excel появились " + ", ".join(r["unmatched_ids"]))
            if r["unreadable_ids"]:
                changes.append("строк без номера " + str(r["unreadable_ids"]))
            pages.append(
                "<li><b>" + r["id"] + "</b> — " + esc(". ".join(changes)) + ".</li>"
            )
    pages += [
        "</ul><h2>Условия измерения</h2>",
        f'<p>Воспроизводимая случайная выборка по заранее заданным группам, seed {selection["seed"]}. Один лёгкий, два средних, шесть сложных, шесть крайне сложных. Исключены листы предыдущей выборки, контроль и известные пилотные примеры. Источник идентифицируется по PDF, странице, номеру вложенного изображения и SHA-256 исходных JPEG-данных. <a href="selection.json">Список источников</a>.</p>',
        "<p>Поиск устьев, OCR, калибровка и границы посчитаны программой. Использованы веса <code>weights/unet.pt</code>, CPU, 4 потока, порог 0.35. Codex выбирал код по коллажу и фрагментам возле ствола. Неоднозначные интервалы оставлены пустыми. Словарь связывает видимый код с текстом в книге. Для серии 3 использован также словарь названий контрольного примера. Каждая ячейка с названием проверена повторным чтением XLSX.</p>",
        "<p>Сумма этапов включает выбор растра, OCR, геометрию, U-Net и трассы, нарезку, визуальное чтение, проверку ответов, чтение оруднения и запись Excel. Отдельно приведено календарное время с ожиданием визуального чтения и публикации. Подготовка среды и словаря разовая. На замерах не вызывался внешний API. Для серии 2 оруднение заполнялось только по числовой подписи, так как цвет там обозначает метр-процент.</p>",
        f'<p>На {len(grouped)} листах видно по несколько панелей. Разбиение скважин на панели полностью совпало на {clean_groups} из них. В Excel записаны «Разрез», «Часть» и «Линия». Аудит содержит исходные номера по панелям и автоматическую группировку. <a href="audit.json">Подробные результаты</a>.</p>',
        f"<p>На контроле и на {refined} новых листах серии 3 я повторно прочитал интервалы с возможными растительными остатками и переслаиванием после сверки обозначений с печатным источником. Сумма этапов включает оба просмотра. Отсчёт начинается после импорта Python. В CSV отдельно указано время от создания журнала запуска до первого этапа. Время внешнего API по этому прогону оценить нельзя.</p>",
        f"<p>По запросу на просмотр фрагментов на всю высоту повторно проверено интервалов — {len(detail)}. Из них дополнительно получили код породы — {sum(row['code'] is not None for row in detail)}. Замеры этих листов включают повторный просмотр и ожидание итоговой записи.</p>",
        '<p>Коллажи по печатным легендам трёх серий. <a href="legends/folder1-page9.png">Папка 1</a> · <a href="legends/folder2-page24.png">Папка 2</a> · <a href="legends/folder3-page1.png">Папка 3</a>.</p></html>',
    ]
    (out / "index.html").write_text("".join(pages), encoding="utf8")


def measured_reader(root):
    request = read_json(root / "request/request.json")
    src = read_json(root / "source.json")
    lines = (root / "review/answers.txt").read_text().splitlines()
    wells = [w for w in request["wells"] if w["intervals"]]
    codes = {
        x["interval_id"]: x["code"] for x in read_json(root / "labels.json")["labels"]
    }
    detail_file = root / "review/full-height.json"
    assert len(lines) == len(wells)
    return {
        "source": src,
        "checkpoint_sha256": request["checkpoint_sha256"],
        "catalog_sha256": request["legend"]["catalog_sha256"],
        "collage_sha256": request["legend"]["swatches"]["sha256"],
        "settings": request["settings"],
        "reader_answers": {w["id"]: line for w, line in zip(wells, lines, strict=True)},
        "full_height_review": read_json(detail_file) if detail_file.exists() else None,
        "validated_codes_by_well": {
            w["id"]: [codes[i["id"]] for i in w["intervals"]] for w in wells
        },
    }


def package(runs, out, gold, record=None):
    selection = read_json(runs / "selection.json")
    census = read_json(runs / "audit/manual-head-ids.json")
    for d in ["photos", "audit", "legends"]:
        (out / d).mkdir(exist_ok=True, parents=True)
    from well_processor.legend_reference import DEFAULT_CATALOG
    for file in Path(__file__).with_name("legends").iterdir():
        shutil.copyfile(file, out / "legends" / file.name)
    shutil.copyfile(DEFAULT_CATALOG.with_name("source-rasters.json"), out / "legends/source-rasters.json")
    template = load_workbook(gold, read_only=True, data_only=True)
    template_header = next(template.active.values)[:41]
    template.close()
    records = [
        checked(r, runs, out, census, template_header) for r in selection["cases"]
    ]
    control = score(out / "control/F3_p18_img1.xlsx", gold)
    write_json(out / "control/metrics.json", control)
    write_json(out / "selection.json", selection)
    write_json(out / "audit.json", {"control": control, "sample": records})
    with (out / "timings.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "ID фото",
                "Сложность",
                "Скважин на фото",
                "Точных номеров",
                "Строк Excel",
                "Интервалов",
                "Основных батчей",
                "Повторных батчей",
                *[s + " (с)" for s in PHASE_NAMES],
                "Запуск Python до первого этапа (с)",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["id"],
                    r["difficulty"],
                    r["printed_wells"],
                    r["exact_ids"],
                    r["detected_rows"],
                    r["intervals"],
                    r["primary_batches"],
                    r["retry_batches"],
                    *[f"{r['times'][k]:.3f}".replace(".", ",") for k in PHASES],
                    f"{r['times']['python_startup']:.3f}".replace(".", ",")
                    if "python_startup" in r["times"]
                    else "",
                ]
            )
    html_report(out, records, control, selection)
    if record:
        control_root = runs / "control-final"
        write_json(
            record,
            {
                "seed": selection["seed"],
                "reader": "Codex",
                "interval_batch_size": 16,
                "device_used": "CPU",
                "torch_threads": 4,
                "time_basis": "Seconds after importing Python modules. active_total excludes queue time; wall_to_xlsx includes it.",
                "control": {
                    **measured_reader(control_root),
                    "metrics": control,
                    "times": read_json(control_root / "times.json"),
                },
                "sample": [{**r, **measured_reader(runs / r["id"])} for r in records],
            },
        )
    zip_path = out.parent / "architecture-15.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for path in sorted(out.rglob("*")):
            rel = path.relative_to(out)
            if path.is_file() and rel.parts[0] != "control":
                z.write(path, rel)
    with ZipFile(zip_path) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith(".xlsx")]) == 15
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("gold", type=Path)
    p.add_argument(
        "--record",
        type=Path,
        help="Сохранить ответы по интервалам и результаты проверки",
    )
    a = p.parse_args()
    package(a.runs, a.out, a.gold, a.record)
