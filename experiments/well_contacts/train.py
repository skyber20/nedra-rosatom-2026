"""Common native-pixel training loop for U-Net and YOLO26 semantic heads.

Both use identical sampled windows, flips, targets, AdamW, update count and
validation criterion. Random initialization is deliberate; this is a controlled
baseline, not each architecture's independently optimized training recipe.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from experiments.synthetic_contacts.model import ContactNet, segmentation_loss
from experiments.well_contacts.atlas import sha256, write_json
from experiments.well_contacts.evaluate import THRESHOLDS, checked_samples
from experiments.well_contacts.extract import candidates
from experiments.well_contacts.metrics import score_cases
from experiments.well_contacts.models import predict
from experiments.well_contacts.selection import selection_key, selection_policy


def build_model(kind):
    if kind == "unet":
        return ContactNet(12), {"base": 12}
    if importlib.metadata.version("ultralytics") != "8.4.227":
        raise RuntimeError("Use ultralytics==8.4.227 for this declared comparison")
    from ultralytics.nn.tasks import SemanticSegmentationModel
    model = SemanticSegmentationModel("yolo26s-sem.yaml", ch=3, nc=2, verbose=False)
    return model, {"yaml": model.yaml}


def sample_window(dataset, record, rng):
    rgb = np.array(Image.open(dataset/record["image"]).convert("RGB"))
    mask = np.array(Image.open(dataset/record["mask"]))
    valid = np.array(Image.open(dataset/record["valid"]))
    annotation = json.loads((dataset/record["annotation"]).read_text())
    if rgb.shape[1] != 256 or rgb.shape[0] < 256:
        raise ValueError("Expected native 256-wide well strip")
    y0 = int(rng.integers(rgb.shape[0]-256+1))
    x = annotation["shaft"]["x"]
    image, target, weight = rgb[y0:y0+256], mask[y0:y0+256], valid[y0:y0+256]/255.
    if rng.random() < .5:
        image, target, weight = image[:, ::-1], target[:, ::-1], weight[:, ::-1]
        x = 255-x
    points = np.array([p["point_px"][1]-y0 for p in annotation["intersections"]], dtype=np.float32)
    rows = np.arange(256, dtype=np.float32)
    heat = np.exp(-.5*((rows[:, None]-points[None, :])/.6)**2).max(1) if len(points) else np.zeros(256, np.float32)
    # Exclude rows outside the supplied shaft from the point auxiliary task.
    axis_valid = ((rows+y0 > annotation["shaft"]["top"]) & (rows+y0 < annotation["shaft"]["bottom"]))
    axis_valid &= weight[:, round(x)] > .5
    return image, target, weight, x, heat, axis_valid


def native_contact_logits(outputs, kind, size):
    # YOLO's auxiliary coarse head is deliberately excluded in this common-loss
    # experiment. Its native main head is retained, then upsampled for the loss.
    if isinstance(outputs, (tuple, list)):
        outputs = outputs[0]
    if outputs.ndim != 4 or outputs.shape[1] != (1 if kind == "unet" else 2):
        raise ValueError("Expected native background/contact logits")
    logits = outputs if kind == "unet" else outputs[:, 1:2]-outputs[:, :1]
    return F.interpolate(logits.float(), size, mode="bilinear", align_corners=False)


def axis_loss(logits, xs, heat, valid):
    indices = torch.arange(logits.shape[0], device=logits.device)
    left = xs.floor().long().clamp(0, logits.shape[-1]-1)
    right = (left+1).clamp(max=logits.shape[-1]-1)
    delta = xs-left
    profile = logits[indices, 0, :, left]*(1-delta[:, None])+logits[indices, 0, :, right]*delta[:, None]
    loss = F.binary_cross_entropy_with_logits(profile, heat, reduction="none",
                                             pos_weight=torch.tensor(10., device=logits.device))
    return (loss*valid).sum()/valid.sum().clamp_min(1)


def validate(model, kind, dataset, records, device, selection="layers", presence_tolerance=5):
    cases = []
    for record in records:
        rgb = np.array(Image.open(dataset/record["image"]).convert("RGB"))
        annotation = json.loads((dataset/record["annotation"]).read_text())
        probability = predict(model, kind, rgb, device)
        points = candidates(probability, annotation["shaft"], min(THRESHOLDS))
        cases.append({"id": record["id"], "truth_y": [p["point_px"][1] for p in annotation["intersections"]],
                      "bounds_y": [annotation["shaft"]["top"], annotation["shaft"]["bottom"]], "points": points})
    trials = []
    for threshold in THRESHOLDS:
        metrics = score_cases([{"id": c["id"], "truth_y": c["truth_y"], "bounds_y": c["bounds_y"],
                                "predicted_y": [p["y_px"] for p in c["points"] if p["score"] >= threshold]}
                               for c in cases], presence_tolerance=presence_tolerance)
        trials.append({"threshold": threshold, "metrics": metrics})
    return max(trials, key=lambda r: selection_key(r["metrics"], selection, r["threshold"])), trials


def run(args):
    dataset, output = args.dataset, args.output
    policy = selection_policy(args.selection, args.presence_tolerance)
    train = checked_samples(dataset, "train")
    val = checked_samples(dataset, "val")
    if args.smoke:
        val = val[:6]
    # Verify training masks too: changed labels invalidate a comparison.
    for record in train:
        for key in ("mask", "valid"):
            if sha256(dataset/record[key]) != record[key+"_sha256"]:
                raise ValueError("Changed training label")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, config = build_model(args.model)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    plan = {"model": args.model, "configuration": config, "initialization": "random, no pretrained weights",
            "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "sampled_windows": args.steps*args.batch_size, "augmentation": "native 256x256 crop + horizontal flip only",
            "loss": "weighted BCE(pos=10)+0.5 Dice + 0.5 axis BCE(pos=10, Gaussian sigma=0.6px)",
            "selection": "validation-only " + args.selection + ", coarse intersections, same thresholds",
            "selection_policy": policy,
            "parameter_count": sum(p.numel() for p in model.parameters()), "smoke_only": args.smoke,
            "dataset_manifest_sha256": sha256(dataset/"manifest.json"), "test_read": False,
            "code_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
            "torch": torch.__version__, "device": args.device}
    write_json(output/"protocol.json", plan)
    (output/"train-source.py").write_bytes(Path(__file__).read_bytes())
    history, best_score, best_selection = [], None, None
    start = time.monotonic()
    for step in range(1, args.steps+1):
        model.train()
        batch = [sample_window(dataset, train[int(rng.integers(len(train)))], rng) for _ in range(args.batch_size)]
        rgb, target, valid, xs, heat, axis_valid = (np.stack([b[i] for b in batch]) for i in range(6))
        inputs = torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))).to(args.device).float()
        inputs = inputs/127.5-1 if args.model == "unet" else inputs/255.
        target = torch.from_numpy(target[:, None].copy()).to(args.device).float()
        valid = torch.from_numpy(valid[:, None].copy()).to(args.device).float()
        logits = native_contact_logits(model(inputs), args.model, (256, 256))
        loss = segmentation_loss(logits, target, valid)
        loss += .5*axis_loss(logits, torch.tensor(xs, device=args.device, dtype=torch.float32),
                             torch.tensor(heat, device=args.device), torch.tensor(axis_valid, device=args.device))
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % args.validate_every == 0 or step == args.steps:
            model.eval()
            with torch.inference_mode():
                selected, trials = validate(model, args.model, dataset, val, args.device,
                                            args.selection, args.presence_tolerance)
            score = selection_key(selected["metrics"], args.selection, selected["threshold"])
            record = {"step": step, "loss": float(loss.detach()), "selection": selected, "trials": trials}
            history.append(record)
            write_json(output/"history.json", history)
            state = {"format": "well-contacts/common-v1", "kind": args.model, "config": config,
                     "base": config.get("base"), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                     "step": step, "threshold": selected["threshold"], "tile": 256, "seed": args.seed,
                     "selection_policy": policy, "selection_key": score}
            torch.save(state, output/"last.pt")
            if best_score is None or score > best_score:
                best_score = score
                best_selection = selected
                torch.save(state, output/"best.pt")
            print(json.dumps({"step": step, "loss": record["loss"],
                              "val_interval_f2": selected["metrics"]["structure"]["intervals"]["f2"],
                              "val_f1_1px": selected["metrics"]["tolerances_px"]["1"]["f1"],
                              "elapsed_s": time.monotonic()-start}), flush=True)
    write_json(output/"completed.json", {"elapsed_s": time.monotonic()-start,
                                         "selection_policy": policy, "best_selection_key": best_score,
                                         "best_val_f1_1px": best_selection["metrics"]["tolerances_px"]["1"]["f1"],
                                         "best_validation": best_selection,
                                         "best_sha256": sha256(output/"best.pt"), "test_evaluated": False,
                                         "smoke_only": args.smoke})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("unet", "yolo"), required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--selection", choices=("layers", "pixel-f1"), default="layers")
    parser.add_argument("--presence-tolerance", type=float, default=5,
                        help="native-pixel gate for boundary identity, before interval completeness and pixel error")
    parser.add_argument("--smoke", action="store_true", help="at most 3 updates and only six validation strips; not a model comparison")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.validate_every) < 1 or args.learning_rate <= 0:
        parser.error("Counts and learning rate must be positive")
    if args.smoke and args.steps > 3:
        parser.error("Smoke runs must explicitly specify --steps 1, 2 or 3")
    run(args)
