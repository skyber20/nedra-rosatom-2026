"""Local symbol matching and the develop reader, against the same fixed interval geometry."""

import time
import os
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path

from .legend_vlm import RESULT_SCHEMA, label, validate_result
from .records import read_json, sha256
from .visual_reader import LOCAL_MODEL, atomic_record, id_legend, responses


def saved_stroke_board(directory, request, well, ids):
    """Rebuild only the two texture samples from saved contacts if the primary reader fails."""
    from PIL import Image
    from .interval_crops import load_tracks, make_board
    root = directory.parent
    extraction, traces = root/"extraction", root/"traces"
    if (sha256(extraction/"manifest.json") != request["manifest_sha256"]
            or sha256(traces/"contacts.json") != request["contacts_sha256"]):
        raise ValueError("Сохранённая геометрия изменилась")
    part = next(p for p in request["parts"] if p["id"] == well["part_id"])
    section = next(s for s in read_json(traces/"contacts.json")["sections"] if s["id"] == part["section_id"])
    trace = section["parts"][part["part"]-1]
    axes = [(f"{part['id']}:w{w['well_index']:03}", w["axis_in_part_px"]) for w in trace["wells"]]
    by_id = {i["id"]: i for i in well["intervals"]}
    intervals = [dict(by_id[k]) for k in ids]
    source = extraction/section["image"]
    if sha256(source) != section["image_sha256"]:
        raise ValueError("Растр для сравнения контуров изменился")
    with TemporaryDirectory() as work, Image.open(source) as image:
        target = Path(work)
        make_board(image, dict(part, sampling_axes=axes), well, intervals, load_tracks(traces, trace), target, "board.png")
        return (target/"board.png").read_bytes(), intervals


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
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp)/"labels.json"
        atomic_record(staged, result)
        atomic_record(audit/"batches.json", {"provider": LOCAL_MODEL, "request_sha256": digest,
                      "labels_sha256": sha256(staged), "seconds": time.perf_counter()-started, "calls": []})
        os.link(staged, output)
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

    def recover(well, batch, error):
        from .canny_lithology import legend_strokes
        reference, codes = id_legend(directory, request["legend"])
        ids = batch["interval_ids"]
        png, intervals = saved_stroke_board(directory, request, well, ids)
        rows = local_rows(png, intervals, codes, legend_strokes(reference, tuple(codes)))
        reason = type(error.__cause__ or error).__name__
        for row in rows:
            row["provider_error"] = reason
        calls.append({"fallback": LOCAL_MODEL, "error": reason, "ids": ids, "well": well["number"]})
        return rows

    args = SimpleNamespace(request=directory, output=output, model=config["VLM_MODEL"],
                           endpoint=config["VLM_BASE_URL"], timeout=config.get("timeout", 30), workers=workers,
                           reasoning_effort="none", visual_ids=False, on_batch_error=recover)
    with TemporaryDirectory(dir=output.parent) as temp:
        args.output = Path(temp)/"labels.json"
        label(args, chat=chat)
        atomic_record(audit/"batches.json", {"provider": config["VLM_MODEL"], "mode": "develop",
                      "request_sha256": sha256(directory/"request.json"), "labels_sha256": sha256(args.output),
                      "seconds": time.perf_counter()-started, "calls": calls})
        os.link(args.output, output)
