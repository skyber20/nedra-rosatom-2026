"""Score only the visual references fixed before inference. No network access."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from ..run import write_json
from .prepare import read


def costs(records, prices):
    bill = {"input": 0, "cached_input": 0, "output": 0, "reasoning": 0}
    for row in records:
        usage = row.get("usage") or {}
        token_counts = (usage.get("input_tokens"), (usage.get("input_tokens_details") or {}).get("cached_tokens"),
                        usage.get("output_tokens"), (usage.get("output_tokens_details") or {}).get("reasoning_tokens"))
        if any(value is None for value in token_counts):
            return {"complete_usage": False}
        for key, count in zip(bill, token_counts, strict=True):
            bill[key] += count
    charge = ((bill["input"] - bill["cached_input"]) * prices["input"]
              + bill["cached_input"] * prices["cached_input"] + bill["output"] * prices["output"]) / 1e6
    return {"complete_usage": True, **bill, "estimated_rub": charge}


def counts(rows):
    return {"n": len(rows), "sent": sum(r["status"] != "unsent" for r in rows),
            "schema_valid": sum(r["status"] == "valid" for r in rows),
            "protocol_ok": sum(r["protocol_ok"] for r in rows),
            "base_correct": sum(r["base_ok"] is True for r in rows),
            "base_eligible": sum(r["base_ok"] is not None for r in rows),
            "exact_correct": sum(r["exact_ok"] is True for r in rows),
            "exact_eligible": sum(r["exact_ok"] is not None for r in rows),
            "statuses": dict(Counter(r["status"] for r in rows))}


def evaluate(directory):
    plan = read(directory / "registration.json")
    results = read(directory / "results.json")
    preparation = read(directory / "preparation.json")
    timing = read(directory / "timing.json")
    prices = read(directory / "tariff.json")
    by_id = {r["case"]: r for r in results}
    rows = []
    for case in plan["cases"]:
        response = by_id.get(case["id"], {"status": "unsent"})
        applicable = response["status"] == "valid" and response.get("protocol_ok", False)
        rows.append({"case": case["id"], "page": [case["family"], case["page"]], "mode": case["mode"],
                     "geometry": case["origin"], "scope": case["reference_scope"], "gold_base": case["base"],
                     "exact_ids": case["exact_ids"], "compatible_ids": case["compatible_ids"],
                     "status": response["status"], "protocol_ok": response.get("protocol_ok", False),
                     "prediction": response.get("id"), "predicted_base": response.get("base"),
                     "predicted_name": response.get("rock"), "evidence": response.get("evidence"),
                     "elapsed_s": response.get("elapsed_s"),
                     "base_ok": (applicable and response.get("base") == case["base"]) if case["base"] else None,
                     "exact_ok": (applicable and response.get("id") in case["exact_ids"]) if case["exact_ids"] else None})
    durations = [r["elapsed_s"] for r in results]
    return {"all": counts(rows),
            "by_mode": {how: counts([r for r in rows if r["mode"] == how]) for how in ("auto", "manual")},
            "by_reference": {scope: counts([r for r in rows if r["scope"] == scope])
                             for scope in ("sufficient", "mixed", "insufficient")},
            "auto_rejected": sum(c["auto_failure"] is not None for c in plan["cases"]),
            "timing": {**timing, "pdf_to_prepared_s": preparation["total_s"],
                       "pipeline_s": preparation["total_s"] + timing["prepared_files_to_results_s"],
                       "median_request_s": median(durations) if durations else None,
                       "slowest_request_s": max(durations, default=None)},
            "work_usage": costs(results, prices), "probe_usage": costs([read(directory / "probe/result.json")], prices),
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    write_json(args.directory / "metrics.json", evaluate(args.directory))
