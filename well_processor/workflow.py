"""Server-side jobs joining extraction, contact methods, water, ore, VLM and exports."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shlex
import threading
from types import SimpleNamespace

from .develop import ASSETS, export, prepare_request
from .legend_reference import DEFAULT_CATALOG, read_catalog
from .legend_vlm import RESULT_SCHEMA, VLMError, label, validate_result
from .records import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["sections", "scale", "wells", "contacts", "water", "uranium", "vlm", "excel", "model"]
METHODS = {"nvidia": ("Nvidia", "segformer-b2"), "unet": ("U-Net", "unet"), "cv": ("CV", "cv")}
DEFAULT_WEIGHTS = {
    "unet": "weights/unet.pt",
    "nvidia": "weights/segformer-b2.pt",
}


def credentials(path):
    """Only load known server settings; never execute dotenv content or expose keys."""
    names = {"VLM_API_KEY", "SELECTEL_API_KEY", "VLM_BASE_URL", "VLM_MODEL"}
    result = {}
    if path and path.is_file():
        for line in path.read_text().splitlines():
            name, sep, value = line.removeprefix("export ").partition("=")
            if sep and name.strip() in names:
                parts = shlex.split(value, comments=True)
                result[name.strip()] = " ".join(parts)
    result.update({k: os.environ[k] for k in names if os.environ.get(k)})
    return result


def update(folder, **fields):
    path = folder / "status.json"
    state = read_json(path) if path.exists() else {}
    state.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
    temp = folder / ".status.tmp"
    write_json(temp, state)
    temp.replace(path)


def quality(request, labels):
    """Publish omissions and uncertainty, never turn empty fields into zero measurements."""
    wells = request["wells"]
    issues = []
    def add(kind, count, text):
        if count:
            issues.append({"kind": kind, "count": count, "message": text})
    add("well_number", sum(not w["number"] for w in wells), "Не прочитаны номера скважин")
    add("scale", sum(w["vertical_metres_per_pixel"] is None for w in wells), "Нет вертикальной калибровки")
    add("toe", sum(w["toe"] is None for w in wells), "Забой не подтверждён: нижняя часть колонки может быть неполной")
    add("empty", sum(not w["intervals"] for w in wells), "Не определены интервалы скважин")
    add("water", sum(w.get("water_source") == "blue_line_intersection" for w in wells),
        "Глубина воды вычислена по голубой линии без подтверждения напечатанной глубиной")
    add("water_ambiguous", sum(bool(w.get("water_line_candidates_px")) for w in wells),
        "Найдено несколько отметок воды: значение оставлено неопределённым")
    add("lithology", sum(row["code"] is None for row in labels["labels"]), "Не определена порода интервала")
    add("boundary", sum(row.get("geometry_review", False) for row in labels["labels"]), "Алгоритм не разрешил положение границы интервала")
    add("ore", sum(len(w.get("red_ore_intervals", [])) > 1 for w in wells),
        "Несколько красных интервалов: полный список находится на листе «Красные зоны»")
    add("parts", len(request.get("unresolved_wells", [])), "Не установлена часть разреза для скважины")
    return issues


class Workflow:
    def __init__(self, config=None):
        cfg = read_json(config) if config else {}
        base = Path(config).resolve().parent if config else ROOT
        def locate(value):
            return (base / value).resolve()
        self.output = locate(cfg.get("jobs", "outputs/workbench-jobs"))
        self.catalog = locate(cfg["legend_catalog"]) if cfg.get("legend_catalog") else DEFAULT_CATALOG
        read_catalog(self.catalog)
        self.checkpoints = {k: locate(cfg.get("models", {}).get(k, {}).get("checkpoint", str(ROOT / v)))
                            for k, v in DEFAULT_WEIGHTS.items()}
        self.thresholds = {k: cfg.get("models", {}).get(k, {}).get("threshold", .35) for k in DEFAULT_WEIGHTS}
        env = credentials(locate(cfg.get("env_file", str(ROOT / ".env"))))
        self.vlm = {"endpoint": env.get("VLM_BASE_URL", "https://api.tf.selcloud.ru/v1"),
                    "model": env.get("VLM_MODEL", "deepseek-v4.1-flash-1017"),
                    "timeout": 90, "reasoning_effort": "none", **cfg.get("vlm", {})}
        self.api_key = env.get("VLM_API_KEY") or env.get("SELECTEL_API_KEY")
        self.plotly = locate(cfg.get("plotly_js", str(ROOT / "outputs/synthetic-wells/plotly-3.3.0.min.js")))
        runtime = Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
        self.artifact_modules = cfg.get("artifact_modules") or os.environ.get("NEDRA_ARTIFACT_MODULES") or str(runtime/"node_modules")
        self.node = cfg.get("node") or os.environ.get("NEDRA_NODE") or str(runtime/"bin/node")
        self.threads = int(cfg.get("threads", 4))
        self.slot = threading.Lock()
        self.pending = threading.BoundedSemaphore(int(cfg.get("max_jobs", 3)))
        self.output.mkdir(parents=True, exist_ok=True)

    def capabilities(self):
        methods = []
        for key, (title, kind) in METHODS.items():
            packages = ["numpy", "scipy", "PIL"] + ([] if key == "cv" else ["torch"])
            if key == "nvidia":
                packages.append("transformers")
            missing = [p for p in packages if importlib.util.find_spec(p) is None]
            if key != "cv":
                path = self.checkpoints[key]
                if not path.is_file():
                    missing.append("веса модели")
                else:
                    with path.open("rb") as stream:
                        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                            missing.append("веса Git LFS: выполните git lfs pull")
            methods.append({"id": key, "name": title, "architecture": kind, "available": not missing,
                            "reason": "Нет: " + ", ".join(missing) if missing else None})
        exporter = Path(self.node).is_file() and (Path(self.artifact_modules)/"@oai/artifact-tool").exists()
        return {"methods": methods, "default_method": "unet", "stages": STAGES,
                "vlm": {"name": "DeepSeek V4.1 Flash", "model": self.vlm["model"], "available": bool(self.api_key),
                        "reason": None if self.api_key else "На сервере не настроен ключ VLM_API_KEY"},
                "legend": {"name": read_catalog(self.catalog)["source"]["file"], "page": read_catalog(self.catalog)["source"]["page"]},
                "export_available": exporter and self.plotly.is_file()}

    def validate_options(self, options):
        cap = self.capabilities()
        selected = next((m for m in cap["methods"] if m["id"] == options.get("method")), None)
        if selected is None or not selected["available"]:
            raise ValueError("Выбранный метод недоступен. " + (selected["reason"] if selected else "Неизвестный метод."))
        if options.get("vlm") and not self.api_key:
            raise ValueError("Для VLM нужен серверный ключ VLM_API_KEY.")
        if not cap["export_available"]:
            raise ValueError("На сервере не настроены экспорт Excel или локальная библиотека Plotly.")

    def run(self, folder, drawing, page, options):
        try:
            with self.slot:
                self._run(folder, drawing, page, options)
        except Exception as error:
            print(f"Workflow {folder.name}: {type(error).__name__}: {error}", flush=True)
            state = read_json(folder/"status.json")
            stages = state.get("stages", {})
            if state.get("stage") in stages:
                stages[state["stage"]] = "error"
            update(folder, state="error", stages=stages,
                   message="Обработка прервана. Сохранённые этапы доступны в журнале сервера.",
                   error_type=type(error).__name__)
        finally:
            self.pending.release()

    def _run(self, folder, drawing, page, options):
        from .pipeline import process_upload, viewer_archive
        from .contacts import trace_extraction

        stages = {s: "pending" for s in STAGES}
        previous = None
        def progress(stage, message):
            nonlocal previous
            if previous:
                stages[previous] = "done"
            stages[stage] = "running"
            previous = stage
            update(folder, state="running", stage=stage, stages=stages, message=message)
        progress("sections", "Выделяем целые разрезы в исходном разрешении.")
        analysis = folder/"analysis"
        analysis.mkdir()
        extraction = process_upload(drawing, analysis/"extraction", page=page, original_name=drawing.name, include_wells=False)
        if not extraction["sections"]:
            raise ValueError("На странице не найдены геологические разрезы")
        progress("scale", "Сохраняем масштаб и основания калибровки.")
        progress("wells", "Сохраняем устья и координаты скважин.")
        method = options["method"]
        progress("contacts", f"Находим пересечения методом {METHODS[method][0]}.")
        trace_extraction(analysis/"extraction", analysis/"traces", self.checkpoints.get(method),
                         threshold=self.thresholds.get(method), threads=self.threads, method=METHODS[method][1])
        progress("water", "Читаем глубины воды, засечки забоя и отметки устьев.")
        request_dir = analysis/"vlm"
        request_dir.mkdir()
        request = prepare_request(analysis/"extraction", analysis/"traces", request_dir, legend_catalog=self.catalog, progress=progress)
        request["options"] = options
        request["implementation_sha256"] = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
        write_json(request_dir/"request.json", request)
        progress("vlm", "Сопоставляем интервалы с легендой через DeepSeek V4.1 Flash.")
        labels_path = folder/"labels.json"
        note = ""
        if options["vlm"]:
            try:
                label(SimpleNamespace(request=request_dir, output=labels_path, api_key=self.api_key, **self.vlm))
            except (ValueError, OSError, KeyError, TypeError) as error:
                reason = str(error) if isinstance(error, VLMError) else "VLM не завершила сопоставление."
                note = reason + " Названия пород не определены."
                update(folder, vlm_error={"kind": getattr(error, "kind", "processing_failed"), "message": reason})
                print(f"VLM {folder.name}: {type(error).__name__}", flush=True)
                stages["vlm"] = "error"
        else:
            stages["vlm"] = "skipped"
            note = "VLM отключена. Названия пород оставлены неопределёнными."
        if not labels_path.is_file():
            write_json(labels_path, {"schema": RESULT_SCHEMA, "request_sha256": sha256(request_dir/"request.json"),
                                    "producer": "Без сопоставления", "legend": request["legend"]["entries"],
                                    "labels": [{"interval_id": i["id"], "code": None, "evidence": note}
                                               for w in request["wells"] for i in w["intervals"]]})
        labels = validate_result(request_dir, read_json(labels_path))
        previous = None  # Retain skipped/failed VLM status when exporting useful partial data.
        progress("excel", "Проверяем интервалы и формируем целевой Excel.")
        export(SimpleNamespace(request=request_dir, labels=labels_path, output=folder/"result", preview=False,
                               artifact_modules=self.artifact_modules, node=self.node, plotly_js=self.plotly,
                               progress=progress))
        offset, length = viewer_archive(analysis/"extraction", folder/"sections.zip")
        issues = quality(request, labels)
        incomplete = stages["vlm"] == "error" or any(i["kind"] in {
            "well_number", "scale", "toe", "empty", "lithology", "boundary", "parts"
        } for i in issues)
        summary = {"method": method, "sections": len(extraction["sections"]), "wells": len(request["wells"]),
                   "intervals": sum(len(w["intervals"]) for w in request["wells"]),
                   "water": sum(w["water_point"] is not None for w in request["wells"]),
                   "uranium": sum(len(w.get("red_ore_intervals", [])) for w in request["wells"])}
        completion = "partial" if incomplete else "complete"
        write_json(folder/"result/result.json", {"summary": summary, "issues": issues, "completion": completion, "request": request,
                                                 "labels": labels, "extraction": extraction})
        stages["model"] = "done"
        update(folder, state="done", stage=None, stages=stages, completion=completion,
               message="Оцифровка неполная. Причины указаны в диагностике обработки." if incomplete else "Оцифровка завершена. Excel и 3D сформированы.",
               summary=summary, issues=issues, note=note, viewer_index=f"{offset},{length}")
