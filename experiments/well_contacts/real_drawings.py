"""Frozen real-drawing transfer check; candidates are not expert contact labels."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw


PDF_CASES = ("17363-p03", "17435-p03", "17905-p03", "18108-p03",
             "18118-p03", "18118-p31", "Папка_3-p03")
BENCHMARK = Path("outputs/well-contact-benchmark-20261205")
CODE_FILES = (
    "experiments/well_contacts/real_drawings.py",
    "experiments/well_contacts/models.py",
    "experiments/well_contacts/extract.py",
    "experiments/synthetic_contacts/model.py",
    "experiments/georas2vec/pixel_refinement.py",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def native_crop(image, collar, part):
    """Keep the complete part height, with context on both sides of the collar."""
    a, b, c, d = part["source_bbox_px"]
    ox, oy = part["image_origin_px"]
    width = c-a
    left = max(ox, min(int(np.floor(collar[0]))-128, ox+width-256))
    right = min(ox+width, left+256)
    box = [left, oy, right, oy+d-b]
    if not (0 <= left < right <= image.width and 0 <= oy < box[3] <= image.height):
        raise ValueError("Invalid part/crop mapping")
    source_box = [a+left-ox, b, a+right-ox, d]
    return image.crop(box), box, source_box


def map_point(case, xy):
    x, y = (float(v) for v in xy)
    section = [x+case["crop_bbox_px"][0], y+case["crop_bbox_px"][1]]
    source = [x+case["source_bbox_px"][0], y+case["source_bbox_px"][1]]
    return {"point_px": [x, y], "section_point_px": section, "source_point_px": source}


def prepare(project, output, benchmark=BENCHMARK, reuse_cohort=None):
    if output.exists():
        raise FileExistsError("Choose a new experiment directory")
    output.mkdir(parents=True)
    (output/"inputs").mkdir()
    (output/"sections").mkdir()
    snapshot = output/"code-snapshot"
    hashes = {}
    for relative in CODE_FILES:
        path = project/relative
        target = snapshot/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative] = sha256(target)
    models = {}
    for kind, label in (("unet", "UNet"), ("yolo", "YOLO26")):
        checkpoint = project/benchmark/f"common-{kind}-s3101/best.pt"
        selection = project/benchmark/f"comparison-001/{label}/selection.json"
        models[kind] = {"label": label, "checkpoint": str(checkpoint),
                        "checkpoint_sha256": sha256(checkpoint), "selection": str(selection),
                        "selection_sha256": sha256(selection), "thresholds": read_json(selection)}
    if reuse_cohort is not None:
        previous = Path(reuse_cohort).resolve()
        for name in ("cohort.json", "axes.json", "visible-ranges.json", "blind-controls.json"):
            shutil.copy2(previous/name, output/name)
        cohort = read_json(output/"cohort.json")
        for case in cohort["cases"]:
            source = previous/case["image"]
            if sha256(source) != case["image_sha256"]:
                raise ValueError("Original regression strip changed")
            shutil.copy2(source, output/case["image"])
        for section in cohort["sections"]:
            shutil.copy2(previous/section["preview"], output/section["preview"])
        protocol = read_json(previous/"protocol.json")
        protocol.update(created_utc=datetime.now(timezone.utc).isoformat(), models=models, code_sha256=hashes,
                        status="previously viewed real development cohort; before/after diagnostic, not independent test",
                        reused_cohort=str(previous), parent_protocol_sha256=sha256(previous/"protocol.json"),
                        fixed_axes_sha256=sha256(output/"axes.json"))
        write_json(output/"protocol.json", protocol)
        return {"strips": len(cohort["cases"]), "sections": len(cohort["sections"]), "reused_axes": True}
    cases, sections, sheets = [], [], []
    sources = [(case, project/"outputs/section-validation-new/sheets"/case, False) for case in PDF_CASES]
    sources.append(("user-png-17", project/"outputs/well-detection-small-scan/after-png", True))
    for sheet_id, root, all_wells in sources:
        manifest_path = root/"manifest.json"
        manifest = read_json(manifest_path)
        # These are the accepted native exports. The processor is not rerun here.
        sheets.append({"id": sheet_id, "manifest": str(manifest_path),
                       "manifest_sha256": sha256(manifest_path),
                       "original": manifest["source"], "section_count": len(manifest["sections"])})
        for section in manifest["sections"]:
            section_id = f"{sheet_id}-{section['id']}"
            path = root/section["image"]
            image = Image.open(path).convert("RGB")
            section_hash = sha256(path)
            wells = sorted(section["wells"], key=lambda w: (w["mouth_in_section_px"][0], w["mouth_in_section_px"][1]))
            chosen = list(range(len(wells))) if all_wells else sorted({0, (len(wells)-1)//2, len(wells)-1})
            if not wells:
                chosen = []
            overview = image.copy()
            overview.thumbnail((1800, 950))
            sx, sy = overview.width/image.width, overview.height/image.height
            draw = ImageDraw.Draw(overview)
            section_cases = []
            for index in chosen:
                well = wells[index]
                cx, cy = well["mouth_in_section_px"]
                compatible = [(i, p) for i, p in enumerate(section["parts"]) if
                              p["image_origin_px"][0] <= cx < p["image_origin_px"][0]+p["source_bbox_px"][2]-p["source_bbox_px"][0]
                              and p["image_origin_px"][1] <= cy < p["image_origin_px"][1]+p["source_bbox_px"][3]-p["source_bbox_px"][1]]
                if len(compatible) != 1:
                    raise ValueError("Ambiguous section part")
                part_index, part = compatible[0]
                native, box, source_box = native_crop(image, (cx, cy), part)
                case_id = f"{section_id}-w{index+1:02d}"
                image_path = Path("inputs")/(case_id+".png")
                native.save(output/image_path)
                if not np.array_equal(np.asarray(native), np.asarray(image.crop(box))):
                    raise AssertionError("Native pixels changed")
                case = {"id": case_id, "sheet": sheet_id, "section": section_id,
                        "well_id": well.get("id"), "well_index": index,
                        "image": str(image_path), "image_sha256": sha256(output/image_path),
                        "size_px": list(native.size), "section_image": str(path),
                        "section_image_sha256": section_hash,
                        "crop_bbox_px": box, "source_bbox_px": source_box,
                        "image_origin_px": source_box[:2], "part_index": part_index,
                        "part": part, "source_id": section["source_id"], "source_page": section["source_page"],
                        "original": manifest["source"], "mouth_in_section_px": [cx, cy],
                        "mouth_in_strip_px": [cx-box[0], cy-box[1]],
                        "side_context_px": [cx-box[0], box[2]-cx],
                        "height_policy": "complete accepted section part; no shaft-fragment truncation",
                        "resampling": "none", "pixel_scale": None, "expert_ground_truth": None}
                cases.append(case)
                section_cases.append(case_id)
                draw.rectangle((box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy), outline="#cb315d", width=2)
                draw.text((cx*sx+4, max(0, cy*sy-18)), f"{index+1}: {well.get('id') or '?'}", fill="#b40035")
            preview_path = Path("sections")/(section_id+".jpg")
            overview.save(output/preview_path, quality=95)
            sections.append({"id": section_id, "sheet": sheet_id, "image": str(path),
                             "image_sha256": section_hash, "size_px": list(image.size),
                             "preview": str(preview_path), "cases": section_cases,
                             "available_saved_wellheads": len(wells), "selected_wellheads": len(chosen)})
    cohort = {"cases": cases, "sections": sections, "sheets": sheets}
    write_json(output/"cohort.json", cohort)
    protocol = {"schema": "well-contacts/real-drawings-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "selection_before_predictions": True, "selection": "page 3 in six saved PDF cohorts, plus two-section 18118 page 31; left/middle/right saved wellheads per section; all 17 in user PNG",
                "status": "visual transfer audit, not expert-labelled independent accuracy test",
                "cohort_sha256": sha256(output/"cohort.json"), "code_sha256": hashes,
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
                "models": models, "tile": 256, "stride": 192, "candidate_pool_threshold": .1,
                "device": "cpu", "torch_threads": 4, "scale": "native 1:1; no image resize",
                "wellhead_source": "previous saved automatic pipeline outputs; well detection not reevaluated",
                "axis_policy": "same pixel refinement from saved collar for both models; seed retained on failure",
                "range_policy": "full height retained; optional blind manual visible ranges restrict diagnostic points only",
                "expert_metrics": None, "metres": None, "original_cropping_modified": False}
    write_json(output/"protocol.json", protocol)
    return {"strips": len(cases), "sections": len(sections), "sheets": len(sheets)}


def prepare_axes(output):
    from experiments.georas2vec.pixel_refinement import refine_shaft
    cohort = read_json(output/"cohort.json")
    bounds_file = output/"visible-ranges.json"
    ranges = read_json(bounds_file) if bounds_file.exists() else {}
    axes = {}
    for case in cohort["cases"]:
        rgb = np.asarray(Image.open(output/case["image"]).convert("RGB"))
        x, y = case["mouth_in_strip_px"]
        extent = ranges.get("cases", {}).get(case["id"])
        bottom = float(extent["bottom_y_in_strip_px"]) if extent else len(rgb)-1
        if not 0 <= y < bottom < len(rgb):
            raise ValueError("Invalid diagnostic well range: " + case["id"])
        shaft = {"x": x, "top": y, "bottom": bottom,
                 "bottom_status": "blind_manual_visual_extent" if extent else "unknown_full_part_height",
                 "bottom_is_automatically_detected": False}
        try:
            found = refine_shaft(rgb, x, y, bottom)
            shaft["points"] = [[float(xx), yy] for yy, xx in enumerate(found.pop("x_by_y"))]
            shaft["axis_status"] = "pixel_refined_from_saved_collar"
            shaft["axis_evidence"] = found
        except ValueError as error:
            shaft["axis_status"] = "saved_collar_x_retained"
            shaft["axis_warning"] = str(error)
        axes[case["id"]] = shaft
    write_json(output/"axes.json", {"range_sha256": sha256(bounds_file) if bounds_file.exists() else None,
                                     "cases": axes})
    return axes


def infer(output, kind):
    import torch
    from experiments.well_contacts.extract import axis_x, candidates, refine_candidates
    from experiments.well_contacts.models import load_model, predict
    protocol = read_json(output/"protocol.json")
    if sha256(output/"cohort.json") != protocol["cohort_sha256"]:
        raise ValueError("Cohort changed after selection")
    for relative, expected in protocol["code_sha256"].items():
        if sha256(Path(__file__).resolve().parents[2]/relative) != expected:
            raise ValueError("Run inference using the frozen code snapshot: " + relative)
    model_info = protocol["models"][kind]
    for key in ("checkpoint", "selection"):
        if sha256(model_info[key]) != model_info[key+"_sha256"]:
            raise ValueError("Frozen model or threshold changed")
    directory = output/kind
    directory.mkdir(exist_ok=False)
    cohort = read_json(output/"cohort.json")
    axes_path = output/"axes.json"
    if not axes_path.exists():
        prepare_axes(output)
    axes_hash = sha256(axes_path)
    if protocol.get("fixed_axes_sha256", axes_hash) != axes_hash:
        raise ValueError("Fixed regression axes changed")
    axes = read_json(axes_path)["cases"]
    torch.set_num_threads(protocol["torch_threads"])
    model = load_model(kind, model_info["checkpoint"])
    results = []
    for i, case in enumerate(cohort["cases"]):
        start = time.monotonic()
        path = output/case["image"]
        if sha256(path) != case["image_sha256"]:
            raise ValueError("Input strip changed")
        native = Image.open(path).convert("RGB")
        rgb = np.asarray(native)
        shaft = axes[case["id"]]
        probability = predict(model, kind, rgb, tile=protocol["tile"], stride=protocol["stride"])
        coarse = candidates(probability, shaft, protocol["candidate_pool_threshold"])
        refined = refine_candidates(rgb, shaft, coarse)
        points = {}
        for stage, pool in (("coarse", coarse), ("refined", refined)):
            points[stage] = []
            for p in pool:
                if p["score"] < model_info["thresholds"][stage]:
                    continue
                point = dict(p)
                point.update(map_point(case, [float(axis_x(shaft, np.asarray(p["y_px"]))), p["y_px"]]))
                points[stage].append(point)
        record = {"id": case["id"], "axis_status": shaft["axis_status"],
                  "bottom_status": shaft["bottom_status"], "coarse_pool": coarse,
                  "refined_pool": refined, **points, "seconds": time.monotonic()-start}
        write_json(directory/(case["id"]+".json"), record)
        np.savez_compressed(directory/(case["id"]+".npz"), probability=probability)
        overlay = native.copy()
        draw = ImageDraw.Draw(overlay)
        for p in points["refined"]:
            x, y = p["point_px"]
            # Offset markers leave the contact/shaft pixels visible.
            draw.line((x+5, y, x+22, y), fill="#dc2855", width=1)
            draw.ellipse((x+23, y-3, x+29, y+3), outline="#dc2855", width=2)
            draw.text((x+33, y-6), f"{y:.1f}", fill="#a90e36")
        overlay.save(directory/(case["id"]+"-overlay.png"))
        results.append({"id": case["id"], "coarse": len(points["coarse"]), "refined": len(points["refined"]),
                        "geometrically_refined": sum(p["status"] == "refined" for p in points["refined"]),
                        "seconds": record["seconds"]})
        print(json.dumps({"model": kind, "done": i+1, "total": len(cohort["cases"]), **results[-1]}), flush=True)
    write_json(directory/"summary.json", {"model": model_info, "cohort_sha256": protocol["cohort_sha256"],
                                           "axes_sha256": axes_hash, "cases": results, "expert_metrics": None})
    return {"model": kind, "strips": len(results), "candidates": sum(r["refined"] for r in results)}


def report(output):
    cohort, protocol = read_json(output/"cohort.json"), read_json(output/"protocol.json")
    summaries = {k: read_json(output/k/"summary.json") for k in ("unet", "yolo")}
    if len({s["axes_sha256"] for s in summaries.values()}) != 1:
        raise ValueError("Models used different axes")
    axes = read_json(output/"axes.json")["cases"]
    rows, totals = [], {}
    for kind, summary in summaries.items():
        totals[kind] = {"candidates": sum(c["refined"] for c in summary["cases"]),
                        "coarse_candidates": sum(c["coarse"] for c in summary["cases"]),
                        "seconds": sum(c["seconds"] for c in summary["cases"])}
    summary = {"strips": len(cohort["cases"]), "sections": len(cohort["sections"]), "sheets": len(cohort["sheets"]),
               "sheet_section_counts": dict(Counter(s["section_count"] for s in cohort["sheets"])),
               "axis_status": dict(Counter(a["axis_status"] for a in axes.values())),
               "range_status": dict(Counter(a["bottom_status"] for a in axes.values())),
               "models": totals, "expert_metrics": None}
    write_json(output/"summary.json", summary)
    escape = html.escape
    for section in cohort["sections"]:
        rows.append(f'<h2>{escape(section["id"])}</h2><p>Выбрано {len(section["cases"])} из {section["available_saved_wellheads"]} сохранённых устьев.</p><a href="{escape(section["image"])}"><img class="section" loading="lazy" src="{escape(section["preview"])}"></a>')
        for case_id in section["cases"]:
            case = next(c for c in cohort["cases"] if c["id"] == case_id)
            a = axes[case_id]
            records = {k: read_json(output/k/(case_id+".json")) for k in summaries}
            title = f'{case["well_id"] or "номер не прочитан"} · {case["size_px"][0]}×{case["size_px"][1]} px'
            rows.append(f'<details id="{escape(case_id)}"><summary>{escape(title)} — U-Net: {len(records["unet"]["refined"])} / YOLO: {len(records["yolo"]["refined"])} кандидатов</summary>')
            axis_text = "уточнена по штриху" if a["axis_status"] == "pixel_refined_from_saved_collar" else "вертикаль от устья; уточнение не удалось"
            range_text = "ручная оценка видимого предела" if a["bottom_status"] == "blind_manual_visual_extent" else "неизвестна, поиск до низа части разреза"
            rows.append(f'<p>Координаты в полосе; начало в исходном растре: {case["image_origin_px"]}. Ось: {axis_text}. Нижняя граница: {range_text}. <a href="inputs/{escape(case_id)}.png">Исходная полоса</a></p><div class="panes">')
            for label, path in (("Исходник", case["image"]), ("U-Net", f"unet/{case_id}-overlay.png"), ("YOLO26", f"yolo/{case_id}-overlay.png")):
                rows.append(f'<figure><figcaption>{label}</figcaption><img loading="lazy" src="{escape(path)}" width="{case["size_px"][0]}" height="{case["size_px"][1]}"></figure>')
            rows.append('</div><p>Точки и преобразования: ' + ' · '.join(f'<a href="{k}/{escape(case_id)}.json">{k} JSON</a>' for k in summaries) + '</p></details>')
    review = read_json(output/"visual-review.json") if (output/"visual-review.json").exists() else None
    review_html = ''
    if review:
        review_items = []
        for item in review["observations"]:
            link = ''
            if item.get("case"):
                case_id = escape(item["case"])
                link = f' <a href="#'+case_id+'">Полоса</a>'
                if (output/"comparisons"/(item["case"]+".png")).exists():
                    link += f' · <a href="comparisons/{case_id}.png">Сравнение крупно</a>'
            review_items.append(f'<li>{escape(item["observation"])}{link}</li>')
        review_html = '<h2>Визуальная проверка</h2><p>'+escape(review.get("conclusion", ""))+'</p><ul>'+''.join(review_items)+'</ul>'
    drawing_links = []
    for kind, label in (("unet", "U-Net"), ("yolo", "YOLO26")):
        if (output/f"user-17-{kind}.png").exists():
            drawing_links.append(f'<a href="user-17-{kind}.png">Присланный рисунок целиком: {label}</a>')
    extras = '<p>'+' · '.join(drawing_links)+'</p>' if drawing_links else ''
    if protocol.get("reused_cohort"):
        extras = '<p class="notice">Повторная проверка ранее просмотренных рисунков после изменения синтетики. Это данные разработки; независимая реальная точность по ним не измеряется. Полосы и оси сохранены из предыдущего запуска.</p>'+extras
    if (output/"lens-detail.png").exists():
        extras += '<p>Пример неполного восстановления линзы, исходные пиксели:</p><img class="section" src="lens-detail.png">'
    threshold_text = '; '.join(
        f'{label}: до уточнения {protocol["models"][kind]["thresholds"]["coarse"]:g}, '
        f'после {protocol["models"][kind]["thresholds"]["refined"]:g}'
        for kind, label in (("unet", "U-Net"), ("yolo", "YOLO26"))
    )
    page = f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Контакты на реальных чертежах</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172b3e;background:#f3f6f9}}h1{{font-size:30px}}p,li{{line-height:1.6}}a{{color:#135aa2}}details{{background:white;padding:16px;margin:12px 0;border:1px solid #d6e0e8;border-radius:8px}}summary{{cursor:pointer;font-weight:600}}.section{{max-width:100%;max-height:650px;object-fit:contain}}.panes{{display:flex;gap:16px;overflow:auto;max-height:800px;align-items:flex-start}}figure{{margin:0;flex:none}}figcaption{{position:sticky;top:0;background:#e8eff5;padding:8px}}figure img{{display:block;max-width:none}}.notice{{padding:16px;background:#fff4d8;border-left:4px solid #d49d20}}</style>
<h1>U-Net и YOLO26 на ваших чертежах</h1>
<p>{len(cohort['cases'])} полос, {len(cohort['sections'])} разрезов: 7 листов из 6 PDF и присланный PNG с 17 скважинами. Набор выбран до предсказаний: крайние и средняя скважина каждого разреза, все 17 на PNG.</p>
<p class="notice">Это проверка переноса на реальные изображения. Полной экспертной разметки нет: найденные точки являются кандидатами, количество точек не измеряет точность. Точность 1 px на реальных чертежах не подтверждена. Устья взяты из сохранённого автоматического поиска; полный цикл поиска скважины и забоя здесь не оценивается.</p>
<p>Обе модели используют одни исходные полосы и оси, окна 256 px, шаг 192 px. Уменьшения входа нет. Пороги выбраны по синтетической validation: {threshold_text}. Результаты без перенастройки на этих чертежах. Красные отметки сдвинуты вправо от оси, чтобы не закрывать линию; подпись — Y в полосе.</p>
<p>Полная высота части разреза сохранена. Где задан визуальный диапазон ствола, это ручная диагностическая рамка, выбранная до предсказаний, а не автоматически найденный забой. При отсутствии такой рамки поиск идёт до низа части и может включать таблицы и нижний план.</p>
<p><a href="protocol.json">Протокол и веса</a> · <a href="cohort.json">Источники и координаты</a> · <a href="axes.json">Оси и диапазоны</a> · <a href="summary.json">Сводка</a></p>
{extras}{review_html}{''.join(rows)}
<script>function reveal(){{const e=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(e&&e.tagName==='DETAILS')e.open=true}}addEventListener('hashchange',reveal);reveal();</script></html>'''
    (output/"report.html").write_text(page)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "infer", "report"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("unet", "yolo"))
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--reuse-cohort", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.project_root.resolve(), args.output.resolve(), args.benchmark, args.reuse_cohort)
    elif args.action == "infer":
        if not args.model:
            parser.error("infer requires --model")
        result = infer(args.output.resolve(), args.model)
    else:
        result = report(args.output.resolve())
    print(json.dumps(result, ensure_ascii=False))
