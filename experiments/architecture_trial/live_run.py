"""Run one full measured control then the unchanged stratified sample through the live reader."""

import argparse
from contextlib import contextmanager
import fcntl
from datetime import datetime, timezone
from pathlib import Path
import traceback
from tempfile import mkdtemp
from well_processor.records import read_json, write_json
from well_processor.trial import live_workbook
from well_processor.visual_reader import load_config

FILES = ["полная 1 папка .pdf", "папка 2.pdf", "Папка 3.pdf"]


@contextmanager
def case_lock(runs, key):
    locks = runs / ".locks"
    locks.mkdir(exist_ok=True, parents=True)
    with (locks / key).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def run_case(row, folder, runs, output, config, *, control=False):
    key = "control" if control else row["id"]
    with case_lock(runs, key):
        return measured_case(row, folder, runs, output, config, key, control)


def measured_case(row, folder, runs, output, config, key, control):
    root = runs / key
    target = output / ("control" if control else "excel") / (row["id"] + ".xlsx")
    if (
        target.exists()
        and (root / "times.json").is_file()
        and "wall_to_publication" in read_json(root / "times.json")
    ):
        return
    print(
        key,
        "start",
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        flush=True,
    )
    series = int(row["folder"])
    if root.exists() and not (root / "source.json").exists():
        previous = Path(mkdtemp(prefix=key + "-incomplete-", dir=runs))
        root.rename(previous / "stages")
    times = live_workbook(
        folder / FILES[series - 1],
        root,
        target,
        series,
        int(row["page"]),
        int(row["obj"]),
        row["rawhash"],
        4,
        config,
    )
    print(
        key,
        "finished",
        round(times["active_total"], 2),
        round(times["wall_to_publication"], 2),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("control", "sample"))
    p.add_argument("baseline", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("pdf_dir", type=Path)
    p.add_argument("--env", type=Path, required=True)
    args = p.parse_args()
    config = load_config(args.env)
    args.runs.mkdir(parents=True, exist_ok=True)
    if args.mode == "control":
        s = read_json(args.baseline / "control-final/source.json")
        row = {
            "id": s["id"],
            "folder": s["folder"],
            "page": s["page"],
            "obj": s["object_index"],
            "rawhash": s["sha256"],
        }
        run_case(row, args.pdf_dir, args.runs, args.output, config, control=True)
    else:
        source = args.baseline / "selection.json"
        if not (args.output / "control/F3_p18_img1.xlsx").exists():
            raise ValueError("Сначала нужен завершённый контрольный чертёж")
        cases = read_json(source)
        write_json(args.runs / "selection.json", cases)
        failures = []
        for row in cases["cases"]:
            try:
                run_case(row, args.pdf_dir, args.runs, args.output, config)
            except Exception:
                failures.append(row["id"])
                traceback.print_exc()
        if failures:
            raise RuntimeError("Незавершённые листы " + ", ".join(failures))


if __name__ == "__main__":
    main()
