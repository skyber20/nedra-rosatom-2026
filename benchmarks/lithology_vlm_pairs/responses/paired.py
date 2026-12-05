"""Compare saved Responses output against the same frozen visual references."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from ..run import write_json
from .client import choice_type, parse_response
from .evaluate import costs
from .prepare import digest, read
from .run import acknowledged


def score(directory, case, samples):
    row = read(directory / f"response-{case['id']}.json")
    choice = choice_type(samples)
    if row["case"] != case["id"]:
        raise ValueError("Response and crop IDs disagree")
    protocol = acknowledged(row, choice)
    valid = row["status"] == "valid"
    if valid:
        decoded = parse_response(json.loads(row["response"]), choice)
        if decoded.get("id") != row.get("id") or decoded["status"] != "valid":
            raise ValueError("Saved answer and raw response disagree")
    selected = row.get("id")
    in_legend = selected in samples
    member = samples.get(selected, {})
    usable = valid and protocol and in_legend
    base = member.get("base")
    return {"id": selected, "base": base, "name": member.get("name"), "in_legend": in_legend,
            "schema_status": row["status"], "protocol_ok": protocol,
            "visual_candidate": usable and selected in (case["exact_ids"] + case["compatible_ids"]),
            "base_ok": (usable and base == case["base"]) if case["base"] else None,
            "exact_ok": (usable and selected in case["exact_ids"]) if case["exact_ids"] else None,
            "input_tokens": (row.get("usage") or {}).get("input_tokens"),
            "elapsed_s": row["elapsed_s"], "evidence": row.get("evidence")}


def change(a, b):
    if a is None:
        return "unscored"
    if a == b:
        return "both_correct" if a else "both_wrong"
    return "regression" if a else "fix"


def compare(directory):
    audit = read(directory / "pairing.json")
    baseline = Path(audit["baseline"])
    for path, expected in [(baseline / "registration.json", audit["a_registration_sha256"]),
                           (baseline / "results.json", audit["a_results_sha256"]),
                           (baseline / "timing.json", audit["a_timing_sha256"]),
                           (directory / "registration.json", audit["b_registration_sha256"])]:
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"{path.name} changed after pairing")
    a_plan, b_plan = [read(d / "registration.json") for d in (baseline, directory)]
    if a_plan["cases"] != b_plan["cases"] or a_plan["prompt"] != b_plan["prompt"]:
        raise ValueError("Inputs or references differ between rounds")
    results = []
    for case in a_plan["cases"]:
        uid, family = case["id"], case["family"]
        if digest((baseline / f"response-{uid}.json").read_bytes()) != audit["a_response_sha256"][uid]:
            raise ValueError("Historical response changed after pairing")
        for d in (baseline, directory):
            if digest((d / case["asset"]).read_bytes()) != case["sha256"]:
                raise ValueError("Registered target pixels changed")
        a_group, b_group = [plan["catalogues"][family] for plan in (a_plan, b_plan)]
        if a_group["samples"] != b_group["samples"] or a_group["schema"] != b_group["schema"]:
            raise ValueError("ID mapping or schema differs between rounds")
        a, b = [score(d, case, a_group["samples"]) for d in (baseline, directory)]
        results.append({"case": uid, "family": family, "page": case["page"], "crop_mode": case["mode"],
                        "scope": case["reference_scope"], "gold_base": case["base"],
                        "exact_ids": case["exact_ids"], "compatible_ids": case["compatible_ids"],
                        "A": a, "B": b, "base_change": change(a["base_ok"], b["base_ok"]),
                        "exact_change": change(a["exact_ok"], b["exact_ok"])})
    summaries = {}
    for group, d in (("A", baseline), ("B", directory)):
        rows = [r[group] for r in results]
        summaries[group] = {
            "returned": len(rows), "valid": sum(r["schema_status"] == "valid" for r in rows),
            "in_legend": sum(r["in_legend"] for r in rows), "protocol_ok": sum(r["protocol_ok"] for r in rows),
            "base": [sum(r["base_ok"] is True for r in rows), sum(r["base_ok"] is not None for r in rows)],
            "exact": [sum(r["exact_ok"] is True for r in rows), sum(r["exact_ok"] is not None for r in rows)],
            "timing": read(d / "timing.json"), "median_request_s": median(r["elapsed_s"] for r in rows),
            "usage": costs(read(d / "results.json"), read(d / "tariff.json")),
        }
    return {"rounds": summaries, "different_ids": [r["case"] for r in results if r["A"]["id"] != r["B"]["id"]],
            "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    d = parser.parse_args().directory
    result = compare(d)
    write_json(d / "paired.json", result)
    with (d / "paired.csv").open("x", newline="") as out:
        rows = []
        for pair in result["rows"]:
            row = {k: v for k, v in pair.items() if k not in ("A", "B")}
            for mode in ("A", "B"):
                row.update({mode + "_" + k: v for k, v in pair[mode].items()})
            rows.append(row)
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
