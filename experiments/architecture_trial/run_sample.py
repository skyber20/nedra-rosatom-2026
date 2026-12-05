"""Prepare selected sheets one at a time; a failed sheet stays in the sample."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("selection", type=Path)
    p.add_argument("pdf_dir", type=Path)
    p.add_argument("runs", type=Path)
    a = p.parse_args()
    names = ["полная 1 папка .pdf", "папка 2.pdf", "Папка 3.pdf"]
    for r in json.loads(a.selection.read_text())["cases"]:
        folder = int(r["folder"])
        case = a.runs / r["id"]
        case.mkdir(parents=True, exist_ok=True)
        if (case / "source.json").exists():
            continue
        print(r["id"], flush=True)
        with (case / "prepare.log").open("w") as log:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "well_processor.trial",
                    "prepare",
                    str(a.pdf_dir / names[folder - 1]),
                    str(case),
                    r["folder"],
                    r["page"],
                    r["obj"],
                    "--sha256",
                    r["rawhash"],
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            print(f"Failed {r['id']}: {proc.returncode}", flush=True)


if __name__ == "__main__":
    main()
