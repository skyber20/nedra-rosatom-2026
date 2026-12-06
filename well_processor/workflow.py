"""Server-side jobs joining extraction, contact methods, water, ore, VLM and exports."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import threading

from .develop import ASSETS
from .legend_reference import read_catalog
from .records import read_json, write_json
from .trial import DEFAULT_READER

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["sections", "scale", "wells", "contacts", "water", "uranium", "vlm", "excel", "model"]
METHODS = {"nvidia": ("Nvidia", "segformer-b2"), "unet": ("U-Net", "unet"), "cv": ("CV", "cv")}
DEFAULT_WEIGHTS = {
    "unet": "weights/unet.pt",
    "nvidia": "weights/segformer-b2.pt",
}


def detector_weights(method):
    if method == "cv":
        return None
    return ROOT / DEFAULT_WEIGHTS[method]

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
    add("no_wells", int(not wells and not request.get("unresolved_wells")), "На странице не обнаружены скважины")
    add("api", sum(bool(r.get("provider_error")) for r in labels["labels"]), "После сбоя API использовано локальное сопоставление")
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
        "Несколько рудных интервалов. В Excel каждый указан отдельно.")
    add("parts", len(request.get("unresolved_wells", [])), "Не установлена часть разреза для скважины")
    return issues


class Workflow:
    def __init__(self, config=None, *, env_file=None):
        cfg = read_json(config) if config else {}
        base = Path(config).resolve().parent if config else ROOT
        def locate(value):
            return (base / value).resolve()
        self.output = locate(cfg.get("jobs", "outputs/workbench-jobs"))
        self.catalog = locate(cfg["legend_catalog"]) if cfg.get("legend_catalog") else None
        if self.catalog:
            read_catalog(self.catalog)
        self.checkpoints = {k: locate(cfg.get("models", {}).get(k, {}).get("checkpoint", str(detector_weights(k))))
                            for k in DEFAULT_WEIGHTS}
        self.thresholds = {k: cfg.get("models", {}).get(k, {}).get("threshold") for k in DEFAULT_WEIGHTS}
        self.env_file = Path(env_file) if env_file else locate(cfg.get("env_file", str(ROOT / ".env")))
        env = credentials(self.env_file)
        self.vlm = {"endpoint": env.get("VLM_BASE_URL", "https://api.tf.selcloud.ru/v1"),
                    "model": env.get("VLM_MODEL", "deepseek-v4.1-flash-1017"),
                    "timeout": 30, "reasoning_effort": "none", **cfg.get("vlm", {})}
        self.api_key = env.get("VLM_API_KEY") or env.get("SELECTEL_API_KEY")
        plotly = ROOT / "outputs/synthetic-wells/plotly-3.3.0.min.js"
        if not plotly.is_file():
            plotly = ROOT / "well_processor/node_modules/plotly.js-dist-min/plotly.min.js"
        self.plotly = locate(cfg.get("plotly_js", str(plotly)))
        runtime = Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
        self.artifact_modules = cfg.get("artifact_modules") or os.environ.get("NEDRA_ARTIFACT_MODULES") or str(runtime/"node_modules")
        self.explicit_modules = cfg.get("artifact_modules")
        self.node = cfg.get("node") or os.environ.get("NEDRA_NODE") or shutil.which("node") or str(runtime/"bin/node")
        self.workers = int(cfg.get("workers", 4))
        self.threads = int(cfg.get("threads", 4))
        self.device = cfg.get("device", "auto")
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
        exporter = bool(shutil.which(self.node)) and ((ROOT/"well_processor/node_modules/exceljs").is_dir()
                                                      or (Path(self.artifact_modules)/"@oai/artifact-tool").is_dir())
        return {"methods": methods, "default_method": "unet", "default_reader": DEFAULT_READER, "stages": STAGES,
                "vlm": {"name": "DeepSeek V4.1 Flash", "model": self.vlm["model"], "available": bool(self.api_key),
                        "reason": None if self.api_key else "На сервере не настроен ключ VLM_API_KEY"},
                "legend": read_catalog(self.catalog)["source"] if self.catalog else {"name": "По исходному листу или общему справочнику"},
                "export_available": exporter, "scene_available": self.plotly.is_file()}

    def validate_options(self, options):
        cap = self.capabilities()
        selected = next((m for m in cap["methods"] if m["id"] == options.get("method")), None)
        if selected is None or not selected["available"]:
            raise ValueError("Выбранный метод недоступен. " + (selected["reason"] if selected else "Неизвестный метод."))
        if options.get("vlm", True) and not self.api_key:
            raise ValueError("Для VLM нужен серверный ключ VLM_API_KEY.")
        if not cap["export_available"]:
            raise ValueError("На сервере не настроен экспорт Excel.")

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
        from .pipeline import viewer_archive
        from .trial import live_workbook
        from .visual_reader import LOCAL_MODEL

        stages = {s: "pending" for s in STAGES}
        previous = None
        def progress(stage, message):
            nonlocal previous
            if previous:
                stages[previous] = "done"
            stages[stage] = "running"
            previous = stage
            update(folder, state="running", stage=stage, stages=stages, message=message)
        method = options["method"]
        config = ({"VLM_BASE_URL": self.vlm["endpoint"], "VLM_API_KEY": self.api_key,
                   "VLM_MODEL": self.vlm["model"], "reader": options.get("reader", DEFAULT_READER)}
                  if options.get("vlm", True) else {"VLM_MODEL": LOCAL_MODEL, "reader": "local"})
        config.update(node=self.node, artifact_modules=self.explicit_modules, timeout=self.vlm["timeout"])
        analysis, result = folder/"analysis", folder/"result"
        result.mkdir()
        book = result/"Разрез.xlsx"
        live_workbook(drawing, analysis, book, options.get("series", 0), page, options.get("raster"),
                      None, self.threads, config, self.workers, detector=method,
                      checkpoint=self.checkpoints.get(method), threshold=self.thresholds.get(method),
                      catalog=self.catalog, progress=progress, device=self.device)
        request = read_json(analysis/"request/request.json")
        labels = read_json(analysis/"labels.json")
        extraction = read_json(analysis/"extraction/manifest.json")
        progress("model", "Готовим просмотр результатов.")
        scene = False
        if self.plotly.is_file():
            from .workbook_scene import write_scene
            try:
                write_scene(book, request, labels, self.plotly)
                scene = True
            except (OSError, ValueError) as error:
                print(f"Просмотр 3D {folder.name}: {type(error).__name__}", flush=True)
        offset, length = viewer_archive(analysis/"extraction", folder/"sections.zip")
        issues = quality(request, labels)
        completion = "partial" if issues else "complete"
        summary = {"method": method, "reader": labels["producer"], "sections": len(extraction["sections"]),
                   "wells": len(request["wells"])+len(request["unresolved_wells"]), "intervals": len(labels["labels"]),
                   "water": sum(w.get("water_m") is not None for w in request["wells"]),
                   "uranium": sum(len(v) for v in read_json(analysis/"ore-observations.json").values())}
        write_json(result/"result.json", {"summary": summary, "issues": issues, "completion": completion,
                                          "request": request, "labels": labels, "extraction": extraction, "scene": scene})
        stages["model"] = "done" if scene else "skipped"
        update(folder, state="done", stage=None, stages=stages, completion=completion,
               message="Excel готов. Есть значения для проверки." if issues else "Excel готов.",
               summary=summary, issues=issues, viewer_index=f"{offset},{length}")
