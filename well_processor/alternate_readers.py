"""Local symbol matching and the develop reader, against the same fixed interval geometry."""

import time
from types import SimpleNamespace

from .legend_vlm import RESULT_SCHEMA, label, validate_result
from .records import read_json, sha256
from .visual_reader import LOCAL_MODEL, atomic_record, id_legend, responses


def local_rows(png, intervals, codes, references):
    from .canny_lithology import board_votes
    votes = board_votes(png, intervals, codes, references, with_scores=True)
    rows = []
    for key, vote in votes.items():
        # A visible outline has to win on both flanks, with separation from the runner-up.
        found = vote["both_sides_agree"] and vote["similarity"] >= .60 and (vote["margin"] or 0) >= .035
        rows.append({"interval_id": key, "code": vote["candidate"] if found else None,
                     "geometry_review": False, "mixed_lithology": False,
                     "evidence": "Совпадение контуров на обеих сторонах ствола." if found else
                                 "Недостаточно однозначных совпадений печатных знаков.", "reader": LOCAL_MODEL})
    return rows


def label_local(directory, output, audit):
    from .canny_lithology import legend_strokes
    started = time.perf_counter()
    request = read_json(directory/"request.json")
    png, codes = id_legend(directory, request["legend"])
    references = legend_strokes(png, tuple(codes))
    rows = []
    for well in request["wells"]:
        intervals = {i["id"]: i for i in well["intervals"]}
        for batch in well["panels"]["batches"]:
            board = batch["adaptive"]
            path = directory/board["image"]
            if sha256(path) != board["sha256"]:
                raise ValueError("Изменились фрагменты локального распознавания")
            rows.extend(local_rows(path.read_bytes(), [intervals[i] for i in batch["interval_ids"]], codes, references))
    digest = sha256(directory/"request.json")
    result = validate_result(directory, {"schema": RESULT_SCHEMA, "producer": LOCAL_MODEL, "request_sha256": digest,
                                         "legend": request["legend"]["entries"], "labels": rows})
    atomic_record(output, result)
    atomic_record(audit/"batches.json", {"provider": LOCAL_MODEL, "request_sha256": digest,
                  "labels_sha256": sha256(output), "seconds": time.perf_counter()-started, "calls": []})
    return result


def label_develop(directory, output, audit, config, workers):
    """Keep the original prompt, printed captions, fragments and conditional full-height review."""
    started = time.perf_counter()
    request = read_json(directory/"request.json")
    codes = [e["code"] for e in request["legend"]["entries"]]
    fields = {"interval_id": {"type": "string"}, "code": {"type": ["string", "null"], "enum": [*codes, None]},
              "evidence": {"type": "string"}, "geometry_review": {"type": "boolean"},
              "mixed_lithology": {"type": "boolean"}}
    item = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    schema = {"type": "object", "properties": {"labels": {"type": "array", "items": item}},
              "required": ["labels"], "additionalProperties": False}
    calls = []

    def chat(endpoint, model, key, content, timeout, *, reasoning_effort):
        converted = [{"type": "input_text", "text": p["text"]} if p["type"] == "text" else
                     {"type": "input_image", "image_url": p["image_url"]["url"]} for p in content]
        result, record = responses(config, converted, schema, "develop_lithologies", timeout, lambda v: v)
        calls.append(record)
        return result

    args = SimpleNamespace(request=directory, output=output, model=config["VLM_MODEL"],
                           endpoint=config["VLM_BASE_URL"], timeout=45, workers=workers,
                           reasoning_effort="none", visual_ids=False)
    label(args, chat=chat)
    atomic_record(audit/"batches.json", {"provider": config["VLM_MODEL"], "mode": "develop",
                  "request_sha256": sha256(directory/"request.json"), "labels_sha256": sha256(output),
                  "seconds": time.perf_counter()-started, "calls": calls})
