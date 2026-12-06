"""Validation-selected intersection benchmark on complete native well strips."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from experiments.well_contacts.atlas import sha256, write_json
from experiments.well_contacts.extract import candidates, refine_candidates
from experiments.well_contacts.metrics import score_cases
from experiments.well_contacts.models import load_model, predict
from experiments.well_contacts.selection import selection_key, selection_policy


THRESHOLDS = (.1, .2, .35, .5, .65, .8, .9)


def checked_samples(dataset, split):
    manifest = json.loads((dataset/"manifest.json").read_text())
    result = []
    for sample in manifest["samples"]:
        if sample["split"] != split:
            continue
        for key in ("image", "annotation"):
            path = (dataset/sample[key]).resolve()
            if not path.is_relative_to(dataset.resolve()) or sha256(path) != sample[key+"_sha256"]:
                raise ValueError("Changed or external input: " + sample["id"])
        result.append(sample)
    if not result:
        raise ValueError("Empty evaluation split: " + split)
    return result


def threshold_cases(cases, threshold, refined):
    out = []
    for case in cases:
        points = case["refined" if refined else "coarse"]
        out.append({"id": case["id"], "kind": case["kind"], "truth_y": case["truth_y"],
                    "predicted_y": [p["y_px"] for p in points if p["score"] >= threshold]})
        if "bounds_y" in case:
            out[-1]["bounds_y"] = case["bounds_y"]
    return out


def make_preview(dataset, samples, results, output):
    chosen, seen = [], set()
    # First test geometry of each kind was declared in protocol before inference.
    for sample in samples:
        if sample["kind"] not in seen:
            chosen.append(sample)
            seen.add(sample["kind"])
    canvas = Image.new("RGB", (256*len(chosen), 820), "#f2f5f8")
    draw = ImageDraw.Draw(canvas)
    by_id = {case["id"]: case for case in results}
    for i, sample in enumerate(chosen):
        rgb = Image.open(dataset/sample["image"]).convert("RGB")
        annotation = json.loads((dataset/sample["annotation"]).read_text())
        d = ImageDraw.Draw(rgb)
        x = annotation["shaft"]["x"]
        for point in annotation["intersections"]:
            y = point["point_px"][1]
            d.line([(x-25, y), (x-5, y)], fill=(0, 155, 100), width=2)
        for y in by_id[sample["id"]]["predicted_y"]:
            d.ellipse((x+7, y-3, x+13, y+3), outline=(225, 45, 85), width=2)
        canvas.paste(rgb, (i*256, 45))
        draw.text((i*256+8, 8), sample["kind"], fill="#203047")
        draw.text((i*256+8, 25), "green: truth / red: model", fill="#203047")
    canvas.save(output, quality=94)


def evaluate(dataset, output, specifications, device="cpu", threads=4, validation_dataset=None, controlled=False,
             selection="layers", presence_tolerance=5):
    dataset, output = Path(dataset), Path(output)
    validation_dataset = Path(validation_dataset) if validation_dataset else dataset
    policy = selection_policy(selection, presence_tolerance)
    val = checked_samples(validation_dataset, "val")
    test = checked_samples(dataset, "test")
    if validation_dataset.resolve() != dataset.resolve():
        development = json.loads((validation_dataset/"manifest.json").read_text())
        used_seeds = {s["geometry_seed"] for s in development["samples"]}
        if used_seeds & {s["geometry_seed"] for s in test}:
            raise ValueError("Fresh test shares geometries with development dataset")
    output.mkdir(parents=True, exist_ok=False)
    specs = []
    for name, kind, path in specifications:
        checkpoint = Path(path).resolve()
        if not checkpoint.is_file() or not name.replace("-", "").isalnum():
            raise ValueError("Missing complete checkpoint or unsafe name")
        specs.append({"name": name, "kind": kind, "checkpoint": str(checkpoint), "sha256": sha256(checkpoint)})
    if len({s["name"] for s in specs}) != len(specs):
        raise ValueError("Duplicate model names")
    training_protocols = []
    if controlled:
        for spec in specs:
            path = Path(spec["checkpoint"]).parent/"protocol.json"
            training = json.loads(path.read_text())
            if training.get("smoke_only") or training["dataset_manifest_sha256"] != sha256(validation_dataset/"manifest.json"):
                raise ValueError("Training protocol is a smoke run or uses different development data")
            training_protocols.append(training)
            spec["training_protocol_sha256"] = sha256(path)
        for key in ("seed", "steps", "batch_size", "learning_rate", "sampled_windows", "augmentation", "loss", "selection", "dataset_manifest_sha256"):
            if any(p[key] != training_protocols[0][key] for p in training_protocols):
                raise ValueError("Controlled training mismatch: " + key)
        if any(p.get("selection_policy") != training_protocols[0].get("selection_policy") for p in training_protocols):
            raise ValueError("Controlled training mismatch: selection_policy")
    code = list(Path(__file__).parent.glob("*.py")) + [Path("experiments/georas2vec/pixel_refinement.py"),
                                                       Path("experiments/synthetic_contacts/model.py")]
    snapshot = output/"code-snapshot"
    snapshot.mkdir()
    code_hashes = {}
    for path in code:
        target = snapshot/path.parent.name/path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        code_hashes[str(path)] = sha256(path)
    protocol = {
        "task": "Contacts along a supplied known vertical shaft; independent well detection excluded",
        "dataset_manifest_sha256": sha256(dataset/"manifest.json"), "models": specs,
        "validation_manifest_sha256": sha256(validation_dataset/"manifest.json"),
        "controlled_training": controlled, "training_protocols": training_protocols,
        "thresholds": THRESHOLDS, "selection": "validation-only " + selection, "selection_policy": policy,
        "inference": {"tile": 256, "stride": 192, "scale": 1, "padding": "edge on bottom/right", "blend": "Hann"},
        "refinement": "same optional local refiner; gently sloping y(x), rejected points retained, no merging",
        "stages": ["coarse", "refined"], "test_used_for_selection": False,
        "validation_ids": [s["id"] for s in val], "test_ids": [s["id"] for s in test],
        "preview_ids": [next(s["id"] for s in test if s["kind"] == kind) for kind in dict.fromkeys(s["kind"] for s in test)],
        "code_sha256": code_hashes, "device": device, "torch": torch.__version__,
        "limitations": ["Synthetic same-style-bank test, no independent real expert ground truth",
                        "One common-budget seed does not establish converged or generally superior architecture" if controlled else
                        "Frozen historical models are a baseline, not a controlled architecture-training comparison",
                        "A fractional fitted coordinate does not demonstrate subpixel real accuracy"],
    }
    write_json(output/"protocol.json", protocol)
    torch.set_num_threads(threads)
    reports = {}
    for spec in specs:
        name, kind = spec["name"], spec["kind"]
        started = time.monotonic()
        model = load_model(kind, spec["checkpoint"], device)
        folder = output/name
        folder.mkdir()
        selected = {}
        for split, samples in (("val", val), ("test", test)):
            input_dataset = validation_dataset if split == "val" else dataset
            cases = []
            (folder/split).mkdir()
            for i, sample in enumerate(samples):
                rgb = np.array(Image.open(input_dataset/sample["image"]).convert("RGB"))
                annotation = json.loads((input_dataset/sample["annotation"]).read_text())
                probability = predict(model, kind, rgb, device)
                np.savez_compressed(folder/split/(sample["id"]+".npz"), probability=probability)
                coarse = candidates(probability, annotation["shaft"], min(THRESHOLDS))
                refined = refine_candidates(rgb, annotation["shaft"], coarse)
                cases.append({"id": sample["id"], "kind": sample["kind"], "geometry_seed": sample["geometry_seed"],
                              "truth_y": [p["point_px"][1] for p in annotation["intersections"]],
                              "bounds_y": [annotation["shaft"]["top"], annotation["shaft"]["bottom"]],
                              "opaque_contacts": sum(p["opaque_at_axis"] for p in annotation["intersections"]),
                              "coarse": coarse, "refined": refined})
                if (i+1) % 24 == 0:
                    print(json.dumps({"model": name, "split": split, "wells": i+1}), flush=True)
            write_json(folder/(split+"-predictions.json"), cases)
            if split == "val":
                for stage in ("coarse", "refined"):
                    trials = []
                    for threshold in THRESHOLDS:
                        metrics = score_cases(threshold_cases(cases, threshold, stage == "refined"),
                                              presence_tolerance=presence_tolerance)
                        trials.append({"threshold": threshold, "metrics": metrics})
                    best = max(trials, key=lambda t: selection_key(t["metrics"], selection, t["threshold"]))
                    selected[stage] = best["threshold"]
                    write_json(folder/("validation-"+stage+".json"), {"selected_threshold": best["threshold"], "trials": trials})
                write_json(folder/"selection.json", selected)
            else:
                for stage in ("coarse", "refined"):
                    chosen = threshold_cases(cases, selected[stage], stage == "refined")
                    intervals = []
                    for sample, found in zip(test, chosen):
                        annotation = json.loads((dataset/sample["annotation"]).read_text())
                        ys = sorted(found["predicted_y"])
                        bounds = [annotation["shaft"]["top"]]+ys+[annotation["shaft"]["bottom"]]
                        intervals.append({"id": sample["id"], "image_origin_px": annotation["image_origin_px"],
                                          "candidate_y_px": ys, "intervals": [
                                              {"top_y_px": a, "bottom_y_px": b, "thickness_px": b-a, "lithology": None}
                                              for a, b in zip(bounds[:-1], bounds[1:])],
                                          "status": "model candidates, no geological or metric calibration confirmation"})
                    write_json(folder/("test-"+stage+"-intervals.json"), intervals)
                    metrics = score_cases(chosen, presence_tolerance=presence_tolerance)
                    by_kind = {k: score_cases([c for c in chosen if c["kind"] == k], presence_tolerance=presence_tolerance)
                               for k in sorted({c["kind"] for c in chosen})}
                    key = name+"/"+stage
                    reports[key] = {"threshold": selected[stage], "metrics": metrics, "by_kind": by_kind,
                                    "opaque_contacts": sum(c["opaque_contacts"] for c in cases),
                                    "refinement_status": dict(Counter(p["status"] for c in cases for p in c["refined"])),
                                    "runtime_including_validation_s": time.monotonic()-started}
                    write_json(folder/("test-"+stage+".json"), reports[key])
                    make_preview(dataset, test, chosen, folder/(stage+"-preview.jpg"))
        del model
    report = {"protocol_sha256": sha256(output/"protocol.json"), "results": reports,
              "status": "Common-budget synthetic model comparison, one seed, real expert accuracy unmeasured" if controlled else
                        "Synthetic historical baseline measured; newly trained models and real test remain separate"}
    write_json(output/"report.json", report)
    rows = []
    for name, item in reports.items():
        metrics = item["metrics"]
        tol = metrics["tolerances_px"]
        rows.append(f"<tr><td>{name}</td><td>{metrics['truth_contacts']}</td>"+
                    "".join(f"<td>{tol[t]['matched']} ({tol[t]['recall_all_truth']:.1%})</td>" for t in ("1", "2", "5"))+
                    f"<td>{tol['5']['missed']}</td><td>{tol['5']['false_predictions']}</td><td>{tol['5']['duplicates_near_truth']}</td></tr>")
    html = """<!doctype html><meta charset="utf-8"><title>Пересечения слоёв по скважинам</title>
<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;color:#152538;background:#f8fafc}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #cbd5e1}img{max-width:100%}a{color:#1461ad}</style>
<h1>Пересечения слоёв со скважинами</h1><p>Синтетический тест в исходных пикселях. Ось скважины задана. Пороги выбраны на validation.
Это проверка сохранённых моделей; новые модели на этом датасете ещё не обучались.</p>
<table><tr><th>Модель / этап</th><th>Эталонных контактов</th><th>В пределах 1 px</th><th>2 px</th><th>5 px</th><th>Пропуски, 5 px</th><th>Лишние, 5 px</th><th>Из них дубли</th></tr>"""
    if controlled:
        html = html.replace("Это проверка сохранённых моделей; новые модели на этом датасете ещё не обучались.",
                            "Модели обучены с одинаковым бюджетом и функцией потерь с нуля. Один seed; сходимость и преимущество архитектуры в целом не установлены.")
    html += "".join(rows)+"</table><p>Доля считается от всех эталонных контактов. Лишние точки штрафуются; тонкие слои проверяются отдельно в JSON. Экспертная точность на реальных сканах не измерена.</p>"
    structure_rows = []
    for name, item in reports.items():
        s = item["metrics"]["structure"]
        intervals = s["intervals"]
        structure_rows.append(f'<tr><td>{name}</td><td>{intervals["matched"]}/{intervals["truth"]}</td>'
                              f'<td>{intervals["f2"]:.3f}</td><td>{s["contacts"]["missed"]}</td>'
                              f'<td>{s["contacts"]["extra"]}</td><td>{s["complete_profiles"]}/{s["profiles"]}</td></tr>')
    structure_html = (f'<h2>Сохранение интервалов</h2><p>Критерий выбора: {selection}; допуск для наличия границы '
                      f'{presence_tolerance:g} px. Две стороны каждого интервала должны быть найдены разными соседними '
                      'точками в правильном порядке. Известные устье и низ диапазона служат внешними границами; '
                      'поиск этих объектов здесь не оценивается. Литологические типы не определяются.</p>'
                      '<table><tr><th>Модель / этап</th><th>Сохранённые интервалы</th><th>F2 интервалов</th>'
                      '<th>Пропущенные границы</th><th>Лишние границы</th><th>Полные последовательности</th></tr>'
                      +''.join(structure_rows)+'</table>')
    html = html.replace('<table><tr><th>Модель / этап</th><th>Эталонных контактов</th>',
                        structure_html+'<h2>Точность координат</h2><table><tr><th>Модель / этап</th><th>Эталонных контактов</th>')
    for spec in specs:
        html += f"<h2>{spec['name']}: после уточнения</h2><a href='{spec['name']}/refined-preview.jpg'><img src='{spec['name']}/refined-preview.jpg'></a>"
    html += "<p><a href='report.json'>Все метрики</a> · <a href='protocol.json'>Протокол и контрольные суммы</a></p>"
    (output/"report.html").write_text(html)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", nargs=3, action="append", required=True, metavar=("NAME", "KIND", "CHECKPOINT"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation-dataset", type=Path)
    parser.add_argument("--controlled", action="store_true", help="verify the common training protocols before comparing")
    parser.add_argument("--selection", choices=("layers", "pixel-f1"), default="layers")
    parser.add_argument("--presence-tolerance", type=float, default=5)
    args = parser.parse_args()
    evaluate(args.dataset, args.output, args.model, args.device, args.threads, args.validation_dataset, args.controlled,
             args.selection, args.presence_tolerance)
