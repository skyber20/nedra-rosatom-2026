"""Verify the single-sheet workbooks, evaluate both control files, and package the frozen sample."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from statistics import median, mean
from zipfile import ZipFile, ZIP_DEFLATED

from openpyxl import load_workbook
from well_processor.records import read_json, write_json
from well_processor.visual_reader import id_legend
from .package_results import checked
from .score_control import score


def workbook(path):
    book = load_workbook(path, data_only=True, read_only=True)
    try:
        assert len(book.worksheets) == 1
        return list(book.active.values)
    finally:
        book.close()


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def match_bases(pred, gold, tolerance=0.5):
    """Match boundaries in increasing depth order, without looking at class names."""

    @lru_cache(None)
    def search(i, j):
        if i == len(pred) or j == len(gold):
            return 0, 0.0, ()
        candidates = [search(i + 1, j), search(i, j + 1)]
        if pred[i][0] is not None and gold[j][0] is not None:
            dy = abs(pred[i][0] - gold[j][0])
            if dy <= tolerance:
                count, penalty, pairs = search(i + 1, j + 1)
                candidates.append((count + 1, penalty - dy, ((i, j),) + pairs))
        return max(candidates, key=lambda v: v[:2])

    return search(0, 0)[2]


def control_scores(pred, template, revised, run, out):
    request = read_json(run / "request/request.json")
    catalog = {e["name"]: e["code"] for e in request["legend"]["entries"]}
    other_catalogs = [
        {
            e["name"]: e["code"]
            for e in read_json(Path(__file__).with_name("legends") / filename)["legend"]
        }
        for filename in ("folder1-page9.json", "folder2-page24.json")
    ]
    prediction = {str(r[0]): r for r in workbook(pred)[1:]}
    controls = []
    audit = []
    comparisons = []
    for path in (template, revised):
        if path is None:
            continue
        result = score(pred, path)
        by_name = Counter()
        matches = 0
        correct = 0
        for row in workbook(path)[1:]:
            w = str(row[0])
            if row[0] is None:
                continue
            got = prediction.get(w, ())
            pg = [
                (got[i], got[i + 1])
                for i in range(3, min(len(got) - 1, 39), 2)
                if got[i] is not None or got[i + 1] is not None
            ]
            gg = [
                (row[i], row[i + 1]) for i in range(3, 39, 2) if row[i + 1] is not None
            ]
            by_name.update(n for z, n in gg)
            for i, j in match_bases(pg, gg):
                matches += 1
                correct += pg[i][1] == gg[j][1]
            for i, (z, name) in enumerate(gg):
                comparisons.append(
                    [
                        path.name,
                        w,
                        i + 1,
                        z,
                        name,
                        pg[i][0] if i < len(pg) else None,
                        pg[i][1] if i < len(pg) else None,
                        name in catalog,
                    ]
                )
        for name, n in by_name.items():
            audit.append(
                [
                    path.name,
                    json.dumps(name, ensure_ascii=False),
                    n,
                    catalog.get(name),
                    *(other.get(name) for other in other_catalogs),
                ]
            )
        result.update(
            reference=path.name,
            control_times_s=read_json(run / "times.json"),
            within_half_m=matches,
            exact_names_within_half_m=correct,
            literal_unique=len(by_name),
            literal_absent=[n for n in by_name if n not in catalog],
            slots_outside_dictionary=sum(
                n for name, n in by_name.items() if name not in catalog
            ),
        )
        if path == revised:
            result["wells_outside_partial_reference"] = result.pop("extra_ids")
        controls.append(result)
    write_table(
        out / "literal-names.csv",
        [
            "Файл",
            "Дословная строка в кавычках",
            "Позиций",
            "ID в словаре папки 3",
            "Дословное совпадение в папке 1",
            "Дословное совпадение в папке 2",
        ],
        audit,
    )
    write_table(
        out / "control-slots.csv",
        [
            "Эталон",
            "Скважина",
            "Слой",
            "Подошва в эталоне, м",
            "Тип в эталоне",
            "Подошва в результате, м",
            "Тип в результате",
            "Эталонная строка есть в словаре",
        ],
        comparisons,
    )
    return controls


def ab_results(old, runs, out):
    root = runs / "ab"
    dest = out / "ab"
    dest.mkdir(exist_ok=True)
    pairs = read_json(root / "comparison.json")
    frozen = read_json(root / "frozen.json")
    audit = []
    for record in frozen:
        case = record["case"]
        calls = [read_json(root / f"{case}-{variant}.json") for variant in ("A", "B")]
        assert (
            calls[0]["prompt_sha256"] == calls[1]["prompt_sha256"]
            and calls[0]["model"] == calls[1]["model"]
        )
        for variant, call in zip(("A", "B"), calls, strict=True):
            assert call["image_hashes"] == [
                record["hashes"][f"{case}-legend.png"],
                record["hashes"][f"{case}-{variant}.png"],
            ]
            assert call["reasoning_effort"] == "none" and sorted(
                r["id"] for r in call["rows"]
            ) == sorted(record["ids"])
            audit.append({"case": case, "variant": variant, **call})
        for file, digest in record["hashes"].items():
            data = (root / file).read_bytes()
            assert sha256(data).hexdigest() == digest
            (dest / file).write_bytes(data)
        before = read_json(old / case / "request/request.json")
        current = read_json(runs / case / "request/request.json")
        labels = {
            r["interval_id"]: r
            for r in read_json(runs / case / "labels.json")["labels"]
        }
        originals = {i["id"]: i for w in before["wells"] for i in w["intervals"]}
        wells = [w for w in current["wells"] if w["number"] == record["well"]]
        for pair in (p for p in pairs if p["case"] == case):
            prev = originals[pair["interval_id"]]

            def span(i):
                return [i[key]["source_px"][1] for key in ("top", "bottom")]

            a, b = span(prev)

            def overlap(i):
                c, d = span(i)
                return max(0, min(b, d) - max(a, c)) / max(
                    b - a, d - c, (max(b, d) - min(a, c)), 1
                )

            candidates = [i for w in wells for i in w["intervals"]]
            best = max(candidates, key=overlap, default=None)
            iou = overlap(best) if best else 0
            pair["matched_iou"] = iou
            pair["final_code"] = labels[best["id"]]["code"] if iou >= 0.8 else None
            pair["matched_interval"] = best["id"] if iou >= 0.8 else None
    write_json(dest / "pairs.json", pairs)
    write_json(dest / "calls.json", audit)
    write_table(
        dest / "pairs.csv",
        [
            "Лист",
            "Интервал прежней геометрии",
            "Ручной ID",
            "Обычный фрагмент A",
            "Выбранный вручную фрагмент B",
            "Совпадение геометрии IoU",
            "ID интервала финального прогона",
            "Тип в финальном Excel",
        ],
        [
            [
                p["case"],
                p["interval_id"],
                p["expected"],
                p["A"],
                p["B"],
                p["matched_iou"],
                p["matched_interval"],
                p["final_code"],
            ]
            for p in pairs
        ],
    )
    return pairs


def verify_pixels(root, request, jobs):
    import numpy as np
    from experiments.well_contacts.extract import axis_x
    from well_processor.interval_crops import contact_y, load_tracks

    counts = dict(
        patches=0,
        contact_crossings=0,
        own_shaft_crossings=0,
        other_shaft_crossings=0,
        intervals_without_primary_pixels=0,
        named_without_pixels=0,
    )
    labels = {r["interval_id"]: r for r in read_json(root / "labels.json")["labels"]}
    reviewed = {i for job in jobs if job["retry"] for i in job["ids"]}
    for section in read_json(root / "traces/contacts.json")["sections"]:
        for part in section["parts"]:
            key = f"{section['id']}:p{part['part']}"
            axes = {
                f"{key}:w{w['well_index']:03}": w["axis_in_part_px"]
                for w in part["wells"]
            }
            a, b = part["source_bbox_px"][:2]
            tracks = load_tracks(root / "traces", part)
            for well in (w for w in request["wells"] if w["part_id"] == key):
                for interval in well["intervals"]:
                    boxes = interval["adaptive_texture_boxes_px"]
                    if not boxes:
                        counts["intervals_without_primary_pixels"] += 1
                        counts["named_without_pixels"] += int(
                            bool(labels[interval["id"]]["code"])
                            and interval["id"] not in reviewed
                        )
                    for x0, y0, x1, y1 in boxes:
                        counts["patches"] += 1
                        xs = np.arange(x0, x1)
                        top, _ = contact_y(interval["top"], xs, tracks, (a, b))
                        base, _ = contact_y(interval["bottom"], xs, tracks, (a, b))
                        counts["contact_crossings"] += int(
                            top.max() >= y0 or base.min() <= y1 - 1
                        )
                        for k, axis in axes.items():
                            xx = a + axis_x(axis, np.arange(y0, y1) - b)
                            if ((xx >= x0) & (xx < x1)).any():
                                counts[
                                    "own_shaft_crossings"
                                    if k == well["id"]
                                    else "other_shaft_crossings"
                                ] += 1
    return counts


def write_report(out, records, controls, pairs, photo20, previous):
    def counts(k):
        return sum(r[k] for r in records)

    walls = [r["times"]["wall_to_publication"] for r in records]
    multipanel = [r for r in records if r["visual_groups"] > 1]
    reruns = [r["id"] for r in records if r.get("rerun")]

    def exact(k):
        return sum(p[k] == p["expected"] for p in pairs)

    auto = [p for p in pairs if p["matched_interval"]]
    e = escape
    pages = [
        """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Разрезы — проверка DeepSeek</title><style>body{font:16px/1.5 system-ui;color:#172e36;max-width:1180px;margin:2.5rem auto;padding:0 1.15rem}h1,h2{line-height:1.2}h2{margin-top:2rem}th,td{text-align:left;padding:.45rem .65rem;border-bottom:1px solid #c5d2d7;vertical-align:top}th{background:#e8f0f2}.scroll{overflow:auto}a{color:#095b80}small{color:#475b62}code{background:#eff3f4;padding:0 .2rem}</style>
<h1>Из растра в Excel · проверка DeepSeek</h1>""",
        f"<p>15 листов из трёх папок. По визуальной переписи совпали {counts('exact_ids')} из {counts('printed_wells')} номеров скважин. "
        f"В предыдущем прогоне совпали {sum(r['exact_ids'] for r in previous['sample'])}. Среди {len(multipanel)} листов с несколькими разрезами состав скважин по самостоятельным разрезам полностью совпал на {sum(r['exact_sections'] for r in multipanel)}. "
        f"Для {counts('named')} из {counts('intervals')} интервалов заполнен тип. Полных эталонов для этих 15 листов нет.</p>",
        f"<p>На {sum(r['crop_geometry']['patches'] for r in records)} первичных вырезках перепроверена каждая колонка по двум предсказанным контактам, а каждая строка — по траекториям стволов. Выходов за предсказанный контакт — {sum(r['crop_geometry']['contact_crossings'] for r in records)}, попаданий соседнего ствола — {sum(r['crop_geometry']['other_shaft_crossings'] for r in records)}. Ошибка самой геологической границы может сохраниться.</p>",
        f"<p>От подачи файла до готового XLSX медиана {median(walls):.1f} с, среднее {mean(walls):.1f} с, диапазон {min(walls):.1f}–{max(walls):.1f} с. "
        f"До 10 с обработано {sum(t < 10 for t in walls)} листов, до 30 с — {sum(t < 30 for t in walls)}. "
        f"Параллельность внутри листа ограничена тремя запросами. Разбиение проходит по скважинам, до 16 интервалов в первичном батче. "
        f"Всего {counts('primary_batches')} первичных и {counts('retry_batches')} дополнительных батчей.</p>",
        f"<p>Замеры проведены в локальном процессе на CPU с четырьмя потоками PyTorch. Запуск интерпретатора вынесен за начало измерения. После сверки устьев и панелей целиком повторно обработаны {', '.join(reruns)}. В таблице приведён последний полный прогон каждого файла. Эти листы участвовали в настройке геометрических правил.</p>",
        '<p><a href="timings.csv">Время по этапам, запросы и токены</a> · <a href="audit.json">Полный аудит</a></p>',
        "<h2>Контрольный чертёж F3_p18_img1</h2><p>Первый файл — пример, переданный вместе с заданием. Второй локальный файл с суффиксом «_ред» содержит три из шести скважин. Статус второй версии в оценке жюри неизвестен. Сравнение строк посимвольное, включая регистр, запятые и концевые пробелы.</p>",
        '<div class="scroll"><table><tr><th>Источник</th><th>ID</th><th>Точный тип по порядку</th><th>Числовых пар</th><th>RMSE, м</th><th>Совпали подошвы в пределах 0,5 м</th><th>Из них совпал тип</th><th>Позиции со строкой вне словаря</th></tr>',
    ]
    for c in controls:
        pages.append(
            f"<tr><td>{e(c['reference'])}</td><td>{c['found_ids']}/{c['gold_wells']}</td>"
            f"<td>{c['exact_names']}/{c['gold_named_slots']}</td><td>{c['matched_numeric_slots']}</td>"
            f"<td>{c['rmse_m']:.2f}</td><td>{c['within_half_m']}</td><td>{c['exact_names_within_half_m']}</td>"
            f"<td>{c['slots_outside_dictionary']}/{c['gold_named_slots']}</td></tr>"
        )
    p = previous["control"]
    t = controls[0]["control_times_s"]
    pages += [
        "</table></div>",
        f'<p>На контрольном листе сумма этапов {t["active_total"]:.2f} с, от исходника до сохранения файла {t["wall_to_publication"]:.2f} с. Между подготовкой геометрии и вызовом сервиса был перерыв. На 15 листах все стадии каждого итогового прогона запускались подряд.</p>',
        f"<p>Для исходного Excel прежняя версия с визуальной разметкой Codex давала {p['exact_names']}/{p['gold_named_slots']} точных названий и RMSE {p['rmse_m']:.2f} м на {p['matched_numeric_slots']} парах. В текущем контроле 7351 заканчивается на напечатанном забое 104,4 м. "
        "RMSE посчитана по доступным числовым парам одинакового порядкового номера. При сопоставлении подошв в пределах 0,5 м пары одноразовые, сохраняют порядок, выбираются только по метрам. Точный итоговый взвешенный балл жюри требует эталонных ответов и правил штрафования пустых значений.</p>",
        '<p><a href="control/F3_p18_img1.xlsx">Контрольный Excel</a> · <a href="control-slots.csv">Сравнение по слоям</a> · <a href="literal-names.csv">Дословные названия в двух контрольных файлах</a></p>',
        '<p>Первичный запрос по скважине 7351 целиком доступен для проверки. <a href="control/example-7351/legend.png">Коллаж из запроса</a> · <a href="control/example-7351/intervals.png">Восемь интервалов</a> · <a href="control/example-7351/prompt.txt">Промпт</a> · <a href="control/example-7351/response.json">Ответ сервиса</a></p>',
        "<h2>Сравнение вырезок</h2>",
        f"<p>24 визуально размеченных интервала шести скважин, по восемь интервалов на серию. У каждого из 12 запросов два изображения — коллаж с ID своей папки и четыре подписанные строки. Вариант A использует исходные автоматические фрагменты, B — вырезки, выбранные вручную по исходному растру. Схема ответа, промпт и настройки совпадают, ожидаемые ID зафиксированы заранее. A дал {exact('A')}/24 совпадений, B — {exact('B')}/24. В итоговом прогоне на сопоставимых по геометрии интервалах совпали {sum(p['final_code'] == p['expected'] for p in auto)} из {len(auto)}. Здесь совпадение геометрии требует перекрытия по вертикали IoU ≥ 0,8. Размер и состав батчей в итоговом прогоне другие.</p>",
        '<p><a href="ab/pairs.csv">Ожидаемые и полученные ID</a></p><ul>',
    ]
    for case in dict.fromkeys(p["case"] for p in pairs):
        pages.append(
            f'<li>{case} · <a href="ab/{case}-A.png">Вход A</a> · <a href="ab/{case}-B.png">Вход B</a> · <a href="ab/{case}-legend.png">Коллаж ID</a></li>'
        )
    pages += [
        '</ul><h2>15 результатов</h2><div class="scroll"><table><tr><th>ID и исходник</th><th>Сложность</th><th>Скважины с точным ID</th><th>Панели, вручную / алгоритм</th><th>Заполнено типов</th><th>Запросы первичные + повторные</th><th>Полное время, с</th></tr>'
    ]
    for r in records:
        k = r["id"]
        pages.append(
            f'<tr><td><a href="excel/{k}.xlsx">{k}.xlsx</a><br><a href="photos/{k}.jpg">Растр</a> · <a href="audit/{k}.jpg">Устья крупно</a></td><td>{e(r["difficulty"])}</td><td>{r["exact_ids"]}/{r["printed_wells"]}</td><td>{r["visual_groups"]} / {r["parts"]}</td><td>{r["named"]}/{r["intervals"]}</td><td>{r["primary_batches"]} + {r["retry_batches"]}</td><td>{r["times"]["wall_to_publication"]:.1f}</td></tr>'
        )
    pages += [
        "</table></div><h2>Словари и источник ответа</h2><p>Сервис выбирает код по печатным образцам. Название в ячейке берётся в точности из словаря соответствующей папки. Все непустые ячейки типов проверены по ID из журналов и справочнику. Сопоставление кода с фактурой может быть ошибочным.</p><ul>"
    ]
    for f in (1, 2, 3):
        pages.append(
            f'<li>Папка {f} · <a href="legends/F{f}.png">Коллаж модели</a> · <a href="legends/F{f}.json">ID и исходные строки</a></li>'
        )
    pages += [
        "</ul>",
        f"<p>На отдельном проверочном листе №20 получены линии {', '.join(str(s['line']) for s in photo20)} и распределение {'+'.join(str(len(s['wells'])) for s in photo20)} скважин.</p>",
        "</html>",
    ]
    (out / "index.html").write_text("\n".join(pages))


def verify_layout(photo, runs):
    from well_processor.pipeline import process_upload

    stage = runs / "photo20-final"
    manifest = stage / "manifest.json"
    result = (
        read_json(manifest)
        if manifest.exists()
        else process_upload(photo, stage, include_wells=False)
    )
    if result["source"]["sha256"] != sha256(photo.read_bytes()).hexdigest():
        raise ValueError("Регрессионная проверка относится к другому рисунку")
    groups = [
        {
            "line": s["line"],
            "wells": [w["id"] for w in s["wells"]],
            "parts": len(s["parts"]),
        }
        for s in result["sections"]
    ]
    write_json(runs / "photo20-verification.json", groups)
    return groups


def export_control_example(root, out):
    from well_processor.visual_reader import PROMPT, row_prompt

    request = read_json(root / "request/request.json")
    well = next(w for w in request["wells"] if w["number"] == "7351")
    batch = well["panels"]["batches"][0]
    calls = read_json(root / "review/batches.json")["calls"]
    call = next(
        c for c in calls if not c["retry"] and c["ids"] == batch["interval_ids"]
    )
    dest = out / "control" / "example-7351"
    dest.mkdir(exist_ok=True)
    mosaic, _ = id_legend(root / "request", request["legend"])
    patches = (root / "request" / batch["adaptive"]["image"]).read_bytes()
    assert [sha256(p).hexdigest() for p in (mosaic, patches)] == call["image_hashes"]
    prompt = row_prompt(PROMPT, [i.rsplit(":", 1)[1] for i in batch["interval_ids"]])
    assert sha256(prompt.encode()).hexdigest() == call["prompt_sha256"]
    (dest / "legend.png").write_bytes(mosaic)
    (dest / "intervals.png").write_bytes(patches)
    (dest / "prompt.txt").write_text(prompt, encoding="utf-8")
    write_json(dest / "response.json", call)


def package(old, runs, out, template, revised, record_file=None):
    baseline = read_json(Path(__file__).with_name("measured_run.json"))
    previous = {"control": baseline["control"]["metrics"], "sample": baseline["sample"]}
    census = read_json(old / "audit/manual-head-ids.json")
    selection = read_json(runs / "selection.json")
    header = tuple(workbook(template)[0])
    export_control_example(runs / "control", out)
    for name in ("photos", "audit", "legends"):
        (out / name).mkdir(exist_ok=True)
    records = []
    timing = []
    for case in selection["cases"]:
        rec = checked(case, runs, out, census, header, audit_dir=old / "audit")
        root = runs / rec["id"]
        jobs = read_json(root / "review/batches.json")["calls"]
        req = read_json(root / "request/request.json")
        section_wells = {}
        for w in req["wells"]:
            section_wells.setdefault(w["part_id"].split(":p")[0], []).append(
                w["number"]
            )
        rec["exact_sections"] = sorted(
            sorted(v) for v in section_wells.values()
        ) == sorted(sorted(g) for g in census[rec["id"]])
        earlier = runs / "pre-correction" / rec["id"]
        rec["rerun"] = (earlier / "times.json").is_file()
        if rec["rerun"]:
            rec["superseded_wall_s"] = read_json(earlier / "times.json")[
                "wall_to_publication"
            ]
            rec["superseded_api_calls"] = len(
                read_json(earlier / "review/batches.json")["calls"]
            )
        series = case["folder"]
        dest = out / "legends" / f"F{series}.png"
        mosaic, _ = id_legend(root / "request", req["legend"])
        if dest.exists():
            assert dest.read_bytes() == mosaic
        else:
            dest.write_bytes(mosaic)
        write_json(dest.with_suffix(".json"), req["legend"]["entries"])
        primary_named = sum(
            bool(r["code"]) and not r["mixed"]
            for c in jobs
            if not c["retry"]
            for r in c["rows"]
        )
        recovered = sum(
            bool(r["code"]) and not r["mixed"]
            for c in jobs
            if c["retry"]
            for r in c["rows"]
        )
        rec.update(
            primary_named=primary_named,
            retry_named=recovered,
            cleared_after_line_check=sum(
                "vlm_candidate_code" in r
                for r in read_json(root / "labels.json")["labels"]
            ),
            checkpoint_sha256=req["checkpoint_sha256"],
            catalog_sha256=req["legend"]["catalog_sha256"],
            id_montage_sha256=sha256(mosaic).hexdigest(),
            crop_geometry=verify_pixels(root, req, jobs),
            input_tokens=sum(c["usage"]["input_tokens"] for c in jobs),
            output_tokens=sum(c["usage"]["output_tokens"] for c in jobs),
            reasoning_tokens=sum(
                c["usage"]["output_tokens_details"]["reasoning_tokens"] for c in jobs
            ),
            model_ids=sorted({c["model"] for c in jobs}),
            http_attempt_errors=sum(len(c["attempt_errors"]) for c in jobs),
        )
        assert all(c["image_hashes"][0] == sha256(mosaic).hexdigest() for c in jobs)
        if rec["crop_geometry"]["named_without_pixels"]:
            raise ValueError(f"{rec['id']}: опубликован тип без вырезки или повторного чтения")
        records.append(rec)
        t = rec["times"]
        timing.append(
            [
                rec["id"],
                rec["difficulty"],
                t["source"],
                t["ocr"],
                t["geometry"],
                t["contacts"],
                t["panels"],
                t["visual"],
                t["validate"],
                t["ore"],
                t["xlsx"],
                t["active_total"],
                t["wall_to_publication"],
                rec["primary_batches"],
                rec["retry_batches"],
                rec["input_tokens"],
                rec["output_tokens"],
                rec["reasoning_tokens"],
            ]
        )
    assert len(records) == 15
    write_table(
        out / "timings.csv",
        [
            "ID фото",
            "Сложность",
            "Источник, с",
            "OCR, с",
            "Геометрия без OCR, с",
            "U-Net и трассировка, с",
            "Подготовка вырезок, с",
            "DeepSeek и проверка геометрии ответов, с",
            "Валидация, с",
            "Оруднение, с",
            "Создание XLSX, с",
            "Сумма этапов, с",
            "От входа до файла, с",
            "Первичные запросы",
            "Повторные запросы",
            "Входные токены",
            "Выходные токены",
            "Токены reasoning",
        ],
        timing,
    )
    controls = control_scores(
        out / "control/F3_p18_img1.xlsx", template, revised, runs / "control", out
    )
    pairs = ab_results(old, runs, out)
    photo20 = read_json(runs / "photo20-verification.json")
    confirmed = runs / "photo20-confirmed.json"
    if confirmed.exists():
        assert read_json(confirmed)["sections"] == photo20
    prof = runs / "control-contacts-profile.json"
    if prof.exists():
        controls[0]["contacts_profile_s"] = read_json(prof)
    write_json(
        out / "audit.json",
        {
            "sample": records,
            "control": controls,
            "photo20": photo20,
            "crop_pairs": pairs,
            "reference_sha256": {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in (template, revised)
                if p
            },
        },
    )
    write_report(out, records, controls, pairs, photo20, previous)
    archive = out.parent / (out.name + ".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for record in records:
            for folder, ext in (("photos", "jpg"), ("excel", "xlsx")):
                path = out / folder / (record["id"] + "." + ext)
                z.write(path, path.relative_to(out))
        z.write(out / "timings.csv", "timings.csv")
    with ZipFile(archive) as z:
        assert (
            z.testzip() is None
            and len([n for n in z.namelist() if n.endswith(".xlsx")]) == 15
        )
    if record_file:
        summary = [
            {
                k: r[k]
                for k in (
                    "id",
                    "difficulty",
                    "printed_wells",
                    "exact_ids",
                    "detected_rows",
                    "parts",
                    "exact_sections",
                    "rerun",
                    "exact_groups",
                    "intervals",
                    "named",
                    "primary_batches",
                    "retry_batches",
                    "input_tokens",
                    "output_tokens",
                    "reasoning_tokens",
                    "crop_geometry",
                    "book_sha256",
                    "checkpoint_sha256",
                    "catalog_sha256",
                    "id_montage_sha256",
                    "model_ids",
                )
            }
            | {
                "times_s": {
                    k: round(r["times"][k], 4)
                    for k in (
                        "ocr",
                        "geometry",
                        "contacts",
                        "panels",
                        "visual",
                        "ore",
                        "xlsx",
                        "active_total",
                        "wall_to_publication",
                    )
                }
            }
            for r in records
        ]
        write_json(
            record_file,
            {
                "selection_seed": selection["seed"],
                "device": "CPU",
                "torch_threads": 4,
                "reasoning_effort": "none",
                "max_batch": 16,
                "concurrent_requests": 3,
                "sample": summary,
                "control": controls,
                "photo20": photo20,
                "ab_total": len(pairs),
                "ab_correct": {
                    k: sum(p[k] == p["expected"] for p in pairs) for k in ("A", "B")
                },
            },
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("old", "runs", "out", "template"):
        p.add_argument(arg, type=Path)
    p.add_argument("--revised", type=Path)
    p.add_argument("--layout-photo", type=Path)
    p.add_argument("--record", type=Path, help="Сохранить компактные метрики прогона")
    a = p.parse_args()
    if a.layout_photo:
        verify_layout(a.layout_photo, a.runs)
    package(a.old, a.runs, a.out, a.template, a.revised, a.record)
