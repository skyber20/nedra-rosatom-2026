import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

from geovlm.evaluation.metrics import Scores, score_case
from geovlm.evaluation.reference import load_reference
from geovlm.extraction.measurements import normalize
from geovlm.extraction.schema import SheetExtraction
from geovlm.storage import read_json, write_json


def _references(keys: list[str], gold: Path, case: str | None) -> dict[str, Path]:
    if case is not None and case not in keys:
        raise ValueError(f"В прогоне нет листа {case!r}")
    selected = [case] if case else keys
    if gold.is_file():
        if len(selected) != 1:
            raise ValueError("Для одного файла эталона и пакетного прогона укажите --case")
        return {selected[0]: gold}
    if not gold.is_dir():
        raise ValueError(f"Эталон не найден: {gold}")
    result = {}
    for key in selected:
        paths = [gold / (key + suffix) for suffix in (".xlsx", ".json")]
        matches = [p for p in paths if p.is_file()]
        if len(matches) > 1:
            raise ValueError(f"Два эталона для {key}. Передайте один через --case и --gold")
        if matches:
            result[key] = matches[0]
    if not result:
        raise ValueError("Нет эталонов с именами <case-id>.json или <case-id>.xlsx")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнить сохранённые наблюдения VLM с эталоном")
    parser.add_argument("run", type=Path, help="Папка прогона geo-extract с run.json")
    parser.add_argument("--gold", type=Path, required=True, help="Файл XLSX/JSON либо папка эталонов")
    parser.add_argument("--case", help="ID одного растра из run.json")
    parser.add_argument("--tolerance-m", type=float, required=True, help="Допуск сопоставления границ, метры")
    parser.add_argument("--output", type=Path, help="Путь отчёта, по умолчанию новый JSON внутри прогона")
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_m) or args.tolerance_m < 0:
        parser.error("--tolerance-m должен быть конечным неотрицательным числом")
    try:
        run = read_json(args.run / "run.json")
        references = _references(run["cases"], args.gold, args.case)
        scores = Scores()
        statuses = {}
        for key, path in references.items():
            case_dir = args.run / "cases" / key
            meta_path = case_dir / "meta.json"
            meta = read_json(meta_path) if meta_path.exists() else {"status": "interrupted"}
            status = meta["status"]
            statuses[key] = status
            rows = []
            if status == "ok":
                observations = SheetExtraction.model_validate_json((case_dir / "observations.json").read_bytes())
                raster = meta["raster"]
                rows = normalize(observations, raster["width"], raster["height"], run["catalog"])["rows"]
            score_case(scores, key, load_reference(path), rows, args.tolerance_m)
        result = {"tolerance_m": args.tolerance_m, "reference_status": statuses,
                  "unscored_cases": [k for k in run["cases"] if k not in references],
                  "performance_all_cases": run.get("summary"), "metrics": scores.summary(),
                  "references": {k: str(v.resolve()) for k, v in references.items()},
                  "differences": scores.differences}
        output = args.output or args.run / f"score-{uuid4().hex[:8]}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, result)
        print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
        print(f"Отчёт: {output.resolve()}")
        return 0
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
