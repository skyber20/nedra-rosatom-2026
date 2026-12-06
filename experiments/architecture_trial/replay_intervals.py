"""Rebuild only the lithology boards from frozen geometry and optionally run the real reader."""

import argparse
from collections import Counter
from html import escape
from os.path import relpath
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from experiments.well_contacts.extract import axis_x
from well_processor.develop import new_directory
from well_processor.interval_crops import contact_y, load_tracks, make_board
from well_processor.interval_selector import MAX_COLUMNS, request_gallery
from well_processor.records import read_json, sha256, write_json
from well_processor.visual_reader import label_request, load_config


def verify_interval(part, well, interval, tracks):
    a, b, c, d = part["source_bbox_px"]
    axes = dict(part["sampling_axes"])
    report = interval["crop_selection"]
    boxes = interval["adaptive_texture_boxes_px"]
    assert boxes == [p["box"] for p in report["patches"]] and len(boxes) <= 2
    assert bool(boxes) == (report["state"] == "ready")
    for side in report["sides"].values():
        assert 0 <= side["reachable_columns"] <= side["searched_columns"] <= MAX_COLUMNS
    for patch in report["patches"]:
        l, t, r, bottom = patch["box"]
        x, y, xx, yy = patch["glyph"]
        assert a <= l < r <= c and b <= t < bottom <= d
        assert l < x < xx < r and t < y < yy < bottom
        assert patch["roof_max"] < t and patch["base_min"] > bottom - 1
        xs = np.arange(l, r)
        for end in ("top", "bottom"):
            point = interval[end]
            i = point.get("track")
            if i is not None and 0 <= i < len(tracks) and len(tracks[i]):
                guide, known = contact_y(point, xs, tracks, (a, b))
                assert np.all(t > guide[known]) if end == "top" else np.all(bottom - 1 < guide[known])
        ys = np.arange(t, bottom) - b
        own = a + axis_x(axes[well["id"]], ys)
        assert np.all(own > r - 1) or np.all(own < l)
        for key, axis in axes.items():
            if key != well["id"]:
                peer = a + axis_x(axis, ys)
                mid = (own + peer) * 0.5
                assert np.all(((own < peer) & (r - 1 <= mid)) | ((peer < own) & (l >= mid)))


def rebuild(case, frozen, output):
    source = frozen / "request"
    assert sha256(source / "request.json") == case["request_sha256"]
    q = read_json(source / "request.json")
    contact_path = frozen / "traces/contacts.json"
    manifest_path = frozen / "extraction/manifest.json"
    assert (
        sha256(manifest_path) == q["manifest_sha256"] and sha256(contact_path) == q["contacts_sha256"]
    )
    meta = read_json(manifest_path)
    traced = read_json(contact_path)
    by_id = {w["id"]: w for w in q["wells"]}
    parts = {p["id"]: p for p in q["parts"]}
    totals = Counter()
    stops = Counter()
    wall = perf_counter()
    with new_directory(output) as request_dir:
        (request_dir / "panels").mkdir()
        # Archived context/legend files are read-only inputs. Create every new board separately.
        for file in source.iterdir():
            if file.is_file() and file.name != "request.json":
                (request_dir / file.name).symlink_to(file.resolve())
        for file in (source / "panels").iterdir():
            if not file.name.endswith("-adaptive.png"):
                (request_dir / "panels" / file.name).symlink_to(file.resolve())
        gallery = request_gallery(request_dir, q["legend"])
        board_s = 0.0
        for section, evidence in zip(meta["sections"], traced["sections"], strict=True):
            file = frozen / "extraction" / section["image"]
            assert section["id"] == evidence["id"] and sha256(file) == evidence["image_sha256"]
            with Image.open(file) as image:
                image.load()
                for part in evidence["parts"]:
                    key = f"{section['id']}:p{part['part']}"
                    axes = [
                        (f"{key}:w{w['well_index']:03}", w["axis_in_part_px"]) for w in part["wells"]
                    ]
                    geometry = dict(parts[key], sampling_axes=axes)
                    tracks = load_tracks(frozen / "traces", part)
                    for wid, _ in axes:
                        w = by_id[wid]
                        index = {x["id"]: x for x in w["intervals"]}
                        for batch in w["panels"]["batches"]:
                            items = [index[k] for k in batch["interval_ids"]]
                            old_boxes = [bool(i["adaptive_texture_boxes_px"]) for i in items]
                            before = perf_counter()
                            batch["adaptive"] = make_board(
                                image,
                                geometry,
                                w,
                                items,
                                tracks,
                                request_dir,
                                batch["adaptive"]["image"],
                                mode="bounded",
                                gallery=gallery,
                            )
                            board_s += perf_counter() - before
                            for old, i in zip(old_boxes, items):
                                verify_interval(geometry, w, i, tracks)
                                n = len(i["adaptive_texture_boxes_px"])
                                totals["intervals"] += 1
                                totals[f"patches_{n}"] += 1
                                totals["old_readable"] += old
                                totals["new_readable"] += bool(n)
                                totals["gained"] += bool(n) and not old
                                totals["lost"] += old and not n
                                thin = i["bottom"]["source_px"][1] - i["top"]["source_px"][1] <= 3
                                totals["thin"] += thin
                                totals["thin_readable"] += thin and bool(n)
                                stops.update(s["stop"] for s in i["crop_selection"]["sides"].values())
        original = read_json(source / "request.json")
        for old_well, new_well in zip(original["wells"], q["wells"], strict=True):
            assert (old_well["id"], old_well["number"]) == (new_well["id"], new_well["number"])
            for old, new in zip(old_well["intervals"], new_well["intervals"], strict=True):
                assert all(old[k] == new[k] for k in ("id", "part_id", "order", "top", "bottom"))
        write_json(request_dir / "request.json", q)
        write_json(
            request_dir / "crop-audit.json",
            dict(
                totals=totals,
                stops=stops,
                board_seconds=board_s,
                prepare_verify_seconds=perf_counter() - wall,
            ),
        )
    print(case["case"], dict(totals), round(board_s, 3), flush=True)


def align_reference_rows(references, original, current):
    """Interval numbers shift after an insertion. Match the well and both native XY endpoints."""
    if any(original["source"].get(k) != current["source"].get(k) for k in ("sha256", "page")):
        raise ValueError("Разные исходники геометрии эталона и проверяемого запроса")
    old = {i["id"]: (w["number"], i) for w in original["wells"] for i in w["intervals"]}
    aligned = {}
    for row in references:
        number, sample = old[row["interval_id"]]
        if ("well" in row and number != row["well"]) or (
            "baseline_boxes_px" in row
            and sample.get("texture_source_boxes_px") != row["baseline_boxes_px"]
        ):
            raise ValueError(
                f"{sample['id']}: исходные вырезки эталона не совпадают с архивом разметки"
            )
        candidates = [
            i
            for w in current["wells"]
            if w["number"] == number
            for i in w["intervals"]
            if all(
                max(abs(a - b) for a, b in zip(i[k]["source_px"], sample[k]["source_px"], strict=True))
                <= 1
                for k in ("top", "bottom")
            )
        ]
        if len(candidates) != 1 or candidates[0]["id"] in aligned:
            raise ValueError(f"{number} {sample['id']}: неоднозначное сопоставление по границам")
        aligned[candidates[0]["id"]] = dict(
            original_interval=sample["id"],
            expected=row["expected"],
            top_px=sample["top"]["source_px"],
            bottom_px=sample["bottom"]["source_px"],
        )
    return aligned


def report_run(archive, output, protocol, reference_archive):
    results, sections, overview = [], [], []
    originals = {}
    if protocol["reference"]:
        frozen = archive / "ab/frozen.json"
        if sha256(frozen) != protocol["reference_file_sha256"]:
            raise ValueError("Исходный файл эталонов изменился")
        originals = {
            (group["case"], row["interval_id"]): dict(row, well=group["well"])
            for group in read_json(frozen)
            for row in group["rows"]
        }
    reasons = {
        "contact_lost": "потеря границы",
        "internal_contact": "третья граница",
        "column_limit": "лимит поиска",
        "neighbor_midpoint": "середина до соседа",
        "pinchout": "выклинивание",
        "ambiguous_contact": "неоднозначная линия",
        "shaft_clearance": "слишком близко к стволу",
        "panel_edge": "край панели",
        "crossing_shafts": "пересекающиеся оси",
    }
    verified = []
    for spec in protocol["cases"]:
        case = spec["case"]
        target, baseline = output / case, archive / case
        before = {r["interval_id"]: r for r in read_json(baseline / "labels.json")["labels"]}
        new = read_json(target / "labels.json")
        labels = {r["interval_id"]: r for r in new["labels"]}
        req = read_json(target / "request/request.json")
        case_refs = [i for i in protocol["reference"] if i["case"] == case]
        references = {}
        if case_refs:
            origin = reference_archive / case
            if read_json(origin / "source.json")["sha256"] != spec["source_hash"]:
                raise ValueError(f"{case}: эталон отмечен на другом растре")
            samples = [originals[(case, row["interval_id"])] for row in case_refs]
            if any(
                row[k] != sample[k]
                for row, sample in zip(case_refs, samples, strict=True)
                for k in ("expected", "inside_crop_px")
            ):
                raise ValueError(f"{case}: эталон отличается от замороженной выборки")
            references = align_reference_rows(samples, read_json(origin / "request/request.json"), req)
        crop = read_json(target / "request/crop-audit.json")
        audit = read_json(target / "review/batches.json")
        assert (
            sha256(target / "request/request.json") == new["request_sha256"] == audit["request_sha256"]
        )
        assert sha256(target / "labels.json") == audit["labels_sha256"] and set(before) == set(labels)
        calls = audit["calls"]
        ids_sent = [key for call in calls for key in call["ids"]]
        assert len(set(ids_sent)) == len(ids_sent)
        assert all(
            not c["retry"] and not c["cache_hit"] and c["reasoning_effort"] == "none" for c in calls
        )
        table, intervals, counts = [], [], Counter()
        for w in req["wells"]:
            boards = {
                key: batch["adaptive"]["image"]
                for batch in w["panels"]["batches"]
                for key in batch["interval_ids"]
            }
            for item in w["intervals"]:
                key = item["id"]
                label, old = labels[key], before[key]["code"]
                code = label["code"]
                selection = item["crop_selection"]
                patches = item["adaptive_texture_boxes_px"]
                assert (key in ids_sent) == bool(patches)
                assert patches or code is None
                reason = (
                    "classified"
                    if code
                    else (
                        "empty"
                        if not patches
                        else "geometry_review" if label["geometry_review"] else "model_null"
                    )
                )
                counts[reason] += 1
                counts["old_codes"] += bool(old)
                counts["gained_codes"] += bool(code) and not old
                counts["lost_codes"] += bool(old) and not code
                depths = [item[k]["depth_m"] for k in ("top", "bottom")]
                stops = [selection["sides"][s]["stop"] for s in ("left", "right")]
                match = references.get(key)
                expected = match["expected"] if match else None
                if match:
                    verified.append(
                        dict(
                            case=case,
                            well=w["number"],
                            interval=key,
                            **match,
                            old=old,
                            new=code,
                        )
                    )
                intervals.append(
                    dict(
                        id=key,
                        well=w["number"],
                        depths_m=depths,
                        boxes=patches,
                        stops=stops,
                        expected=expected,
                        old=old,
                        new=code,
                        reason=reason,
                    )
                )
                source = f"{case}/request/{boards[key]}"
                depth = " – ".join("?" if v is None else f"{v:.2f}" for v in depths)
                t = [
                    escape(str(w["number"])),
                    str(item["order"]),
                    depth,
                    f'<a href="{escape(source, quote=True)}">{len(patches)}</a>',
                    escape(old or "null"),
                    escape(code or "null"),
                    " / ".join(reasons.get(x, x) for x in stops),
                ]
                table.append("<tr>" + "".join(f"<td>{x}</td>" for x in t) + "</tr>")
        old_audit = read_json(baseline / "review/batches.json")
        assert old_audit["provider"] == audit["provider"]
        assert {c["image_hashes"][0] for c in calls} == {
            c["image_hashes"][0] for c in old_audit["calls"]
        }
        stats = dict(
            case=case,
            **counts,
            wells=len(req["wells"]),
            panels=len(req["parts"]),
            crop=crop,
            calls=len(calls),
            old_calls=len(old_audit["calls"]),
            vlm_seconds=audit["seconds"],
            stage_seconds=crop["prepare_verify_seconds"] + audit["seconds"],
            model=audit["provider"],
            request_sha256=audit["request_sha256"],
            intervals=intervals,
        )
        results.append(stats)
        cells = [
            case,
            stats["panels"],
            stats["wells"],
            len(intervals),
            crop["totals"]["old_readable"],
            crop["totals"]["new_readable"],
            counts["old_codes"],
            counts["classified"],
            len(calls),
            f'{crop["board_seconds"]:.2f}',
            f'{audit["seconds"]:.2f}',
            f'{stats["stage_seconds"]:.2f}',
        ]
        overview.append("<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
        raw = escape(relpath(baseline / "extraction/context/source.jpg", output), quote=True)
        sections.append(
            f"<details><summary>{case} · {len(intervals)} интервалов</summary><p>"
            f'<a href="{raw}">Исходный чертёж</a> · <a href="{case}/request/request.json">Координаты вырезок</a> · '
            f'<a href="{case}/review/batches.json">Ответы и время запросов</a></p><table>'
            "<tr><th>Скважина</th><th>Интервал</th><th>Глубина, м</th><th>Вырезки на панели</th>"
            "<th>Прежний ID</th><th>Новый ID</th><th>Остановка слева / справа</th></tr>"
            + "".join(table)
            + "</table></details>"
        )
    assert len(verified) == len(protocol["reference"])
    write_json(
        output / "results.json",
        dict(protocol_sha256=sha256(output / "protocol.json"), reference=verified, cases=results),
    )
    gold = "".join(
        "<tr>"
        + "".join(
            f'<td>{escape(str(x or "null"))}</td>'
            for x in (
                g["case"],
                g["well"],
                g["interval"].rsplit(":", 1)[-1],
                g["expected"],
                g["old"],
                g["new"],
            )
        )
        + "</tr>"
        for g in verified
    )
    (output / "index.html").write_text(
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Вырезки пород на пяти сложных листах</title>'
        "<style>body{font:16px/1.45 system-ui;color:#222;max-width:1220px;margin:2rem auto;padding:0 12px}"
        "table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:.45rem .6rem;"
        "border-bottom:1px solid #ccc}th{vertical-align:bottom;background:#f5f7f9}summary{cursor:pointer;"
        "padding:.4rem 0}a{color:#145983}h2{margin-top:1.75rem}</style><main><h1>Вырезки пород на пяти сложных листах</h1>"
        "<p>Из листов сложности 4/4 взяты пять с наибольшим числом пустых строк в прежней нарезке. "
        "В обоих вариантах использованы одинаковые координаты скважин и границ. Прежние ответы взяты из архива. "
        "Новые ответы получены от DeepSeek v4.1 Flash с reasoning=none, до трёх одновременных запросов.</p>"
        "<h2>Покрытие и время</h2><table><tr><th>Фото</th><th>Панели</th><th>Скважины</th><th>Интервалы</th>"
        "<th>С вырезкой прежде</th><th>С вырезкой теперь</th><th>ID прежде</th><th>ID теперь</th><th>Запросы</th>"
        "<th>Панели PNG, с</th><th>Чтение DeepSeek, с</th><th>Этап всего, с</th></tr>"
        + "".join(overview)
        + "</table>"
        "<p>Время этапа включает чтение сохранённых данных, построение и проверку вырезок, запросы и проверку ответов. "
        "Замер начинается после расчёта точек. Число заполненных ID показывает покрытие.</p>"
        "<h2>Интервалы с ранее зафиксированным ID</h2><p>Проектные эталоны сопоставлены по номеру скважины "
        "и координатам кровли и подошвы на исходном растре. "
        + f"Число эталонов с изменившимся номером интервала — {sum(g['original_interval'] != g['interval'] for g in verified)}.</p>"
        + "<table><tr><th>Фото</th><th>Скважина</th><th>Интервал</th><th>Ожидался</th><th>Прежний ID</th><th>Новый ID</th>"
        "</tr>"
        + gold
        + "</table><h2>Вырезки и решения по скважинам</h2>"
        + "".join(sections)
        + '<p><a href="protocol.json">Правило отбора</a> · <a href="results.json">Полный результат JSON</a></p></main></html>',
        encoding="utf-8",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "label", "report"))
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument(
        "--reference-archive", type=Path, help="Геометрия, на которой были заморожены эталоны"
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    protocol = read_json(args.output / "protocol.json")
    if args.stage == "report":
        if protocol["reference"] and args.reference_archive is None:
            p.error("Для сопоставления физических интервалов укажите --reference-archive")
        report_run(args.archive, args.output, protocol, args.reference_archive)
        return
    config = load_config(args.env_file) if args.stage == "label" else None
    for case in protocol["cases"]:
        k = case["case"]
        target = args.output / k
        request = target / "request"
        if args.stage == "prepare":
            rebuild(case, args.archive / k, request)
        elif not (target / "labels.json").exists():
            result = label_request(
                request, target / "labels.json", config, workers=args.workers, audit=target / "review"
            )
            audit = read_json(target / "review/batches.json")
            print(
                k,
                "labels",
                sum(bool(r["code"]) for r in result["labels"]),
                "calls",
                len(audit["calls"]),
                "seconds",
                round(audit["seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
