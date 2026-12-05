"""Use one Responses request for each registered layer. A series can start only once."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import httpx

from ..run import get_settings, write_json
from .client import PROMPT, choice_type, post
from .prepare import digest, read


def checked_asset(directory, entry):
    name = entry["asset"]
    if Path(name).name != name or not name.endswith(".png"):
        raise ValueError("Expected a registered PNG in this run directory")
    data = (directory / name).read_bytes()
    if digest(data) != entry["sha256"]:
        raise ValueError(f"Image changed since registration: {name}")
    return data


def acknowledged(record, choice):
    if not record.get("model_ok") or record.get("reasoning_tokens") != 0:
        return False
    response = json.loads(record["response"])
    fmt = (response.get("text") or {}).get("format") or {}
    return (response.get("object") == "response" and fmt.get("type") == "json_schema"
            and fmt.get("strict") is True and fmt.get("schema") == choice.model_json_schema()
            and (response.get("reasoning") or {}).get("effort") == "none")


def run(directory, env_file):
    started = perf_counter()
    probe = read(directory / "probe/result.json")
    if not (probe.get("status") == "valid" and acknowledged(probe, choice_type(("A", "B")))):
        raise ValueError("The synthetic probe did not confirm the requested model, effort and strict schema")
    raw = (directory / "registration.json").read_bytes()
    stamp = digest(raw)
    if stamp != (directory / "registration.sha256").read_text().split()[0]:
        raise ValueError("Changed registration")
    plan = json.loads(raw)
    cases = plan["cases"]
    if (len(cases) != 10 or len({c["id"] for c in cases}) != 10 or len({c["asset"] for c in cases}) != 10
            or plan["prompt"] != PROMPT):
        raise ValueError("Wrong set of images or prompt")
    legends = {}
    for family, group in plan["catalogues"].items():
        choice = choice_type(group["samples"])
        if choice.model_json_schema() != group["schema"]:
            raise ValueError("Legend schema no longer matches approved IDs")
        legends[family] = (choice, checked_asset(directory, group))
    crops = {c["id"]: checked_asset(directory, c) for c in cases}
    settings = get_settings(env_file)
    write_json(directory / "work-ledger.json", {"maximum_requests": 10, "registration_sha256": stamp,
               "endpoint": "POST /v1/responses", "reasoning": {"effort": "none"}, "temperature": 0,
               "target_first": True, "retries": 0, "input_fields": ["prompt", "target_png", "legend_png"]})
    ready = perf_counter()
    results = []
    with httpx.Client(timeout=settings.timeout_seconds, follow_redirects=False) as http:
        for case in cases:
            choice, sheet = legends[case["family"]]
            row = post(http, settings, choice, crops[case["id"]], sheet)
            row["case"] = case["id"]
            row["protocol_ok"] = acknowledged(row, choice)
            if row["status"] == "valid" and row["protocol_ok"]:
                sample = plan["catalogues"][case["family"]]["samples"][row["id"]]
                row.update(rock=sample["name"], base=sample["base"])
            write_json(directory / f"response-{case['id']}.json", row)
            results.append({k: v for k, v in row.items() if k != "response"})
            if (row["status"] in ("http_error", "transport_error", "invalid_envelope")
                    or (row["status"] == "valid" and not row["protocol_ok"])):
                break
    finish = perf_counter()
    write_json(directory / "results.json", results)
    write_json(directory / "timing.json", {"sent": len(results), "preflight_s": ready - started,
               "api_wall_s": finish - ready, "request_sum_s": sum(r["elapsed_s"] for r in results),
               "prepared_files_to_results_s": finish - started})
    print(f"Recorded {len(results)} work responses in {finish-ready:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    args = parser.parse_args()
    run(args.dir, args.env_file)
