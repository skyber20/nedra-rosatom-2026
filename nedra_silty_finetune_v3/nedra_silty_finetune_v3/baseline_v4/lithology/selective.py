"""A rock name is committed only when spatial and texture evidence agree."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO
from .preprocessing import normalize_patch
from .evidence import ReferenceBank, predict_with_features, sha256

ROOT = Path(__file__).resolve().parents[1]

def extract_patches(image, mask=None, max_patches=64):
    image = image.convert("RGB")
    w, h = image.size
    valid = np.ones((h, w), dtype=bool)
    if mask is not None:
        if mask.size != image.size:
            raise ValueError("Mask and image dimensions differ")
        valid = np.asarray(mask.convert("L")) >= 128
    array = np.asarray(image).copy()
    array[~valid] = 255
    if w < 48 or h < 20:
        return [], [], 0
    window_w, window_h = min(192, w), min(96, h)
    dark = array.min(axis=2) < 180
    def starts(length, size, stride):
        return sorted(set([*range(0, length-size+1, stride), length-size]))
    candidates = []
    for y in starts(h, window_h, max(1, window_h//2)):
        for x in starts(w, window_w, max(1, window_w//2)):
            if valid[y:y+window_h, x:x+window_w].mean() < .9:
                continue
            if dark[y:y+window_h, x:x+window_w].sum() >= 8:
                candidates.append([x, y, x+window_w, y+window_h])
    original_count = len(candidates)
    if len(candidates) > max_patches:
        indices = np.linspace(0, len(candidates)-1, max_patches).round().astype(int)
        candidates = [candidates[i] for i in indices]
    patches = [normalize_patch(Image.fromarray(array[y:b, x:r])) for x, y, r, b in candidates]
    return patches, candidates, original_count

def nonoverlapping_count(boxes):
    selected = []
    for box in boxes:
        l, t, r, b = box
        if all(r <= a or c <= l or b <= d or f <= t for a, d, c, f in selected):
            selected.append(box)
    return len(selected)

def decision_metrics(scores, features, names, policy, bank):
    mean_scores = scores.mean(axis=0)
    order = np.argsort(mean_scores)[::-1]
    best = int(order[0])
    reference = bank.compare(features, best, k=policy["neighbors"])
    limit = float(policy["class_distance_limits"][names[best]])
    return dict(best=best, order=order, mean_scores=mean_scores,
                score=float(mean_scores[best]), margin=float(mean_scores[best]-mean_scores[order[1]]),
                window_agreement=float((scores.argmax(axis=1) == best).mean()),
                reference_support=float(reference["supported"].mean()), reference_distance_limit=limit,
                reference_examples_available=reference["class_examples"],
                reference_votes_required=reference["votes_required"],
                reference_in_range=float((reference["distance"] <= limit).mean()),
                reference_distance_max=float(reference["distance"].max()),
                reference_window_support=reference["supported"].tolist(),
                reference_window_distance=reference["distance"].tolist(),
                nearest_training_examples=reference["nearest_paths"].tolist())

def rejection_reasons(metrics, independent_patches, policy):
    checks = [(metrics["reference_examples_available"] < metrics["reference_votes_required"],
               "insufficient_reference_examples"),
              (independent_patches < policy["min_nonoverlapping_patches"], "insufficient_spatial_evidence"),
              (metrics["score"] < policy["min_score"], "low_score"),
              (metrics["margin"] < policy["min_margin"], "small_class_margin"),
              (metrics["window_agreement"] < policy["min_window_agreement"], "windows_disagree"),
              (metrics["reference_support"] < policy["min_reference_support"], "training_neighbors_disagree"),
              (metrics["reference_in_range"] < policy["min_reference_in_range"], "outside_reference_coverage")]
    return [reason for failed, reason in checks if failed]

def classify_layer(model, image, classes, *, policy, reference_bank, mask=None):
    patches, boxes, original_count = extract_patches(image, mask=mask)
    return classify_patches(model, patches, boxes, classes, policy=policy,
                            reference_bank=reference_bank, original_count=original_count)


def classify_patches(model, patches, boxes, classes, *, policy, reference_bank, original_count=None):
    names = [model.names[i] for i in range(len(model.names))]
    if set(names) != set(classes):
        raise ValueError("Checkpoint classes differ from classes.json")
    if len(patches) != len(boxes):
        raise ValueError("Each image window needs coordinates")
    if original_count is None:
        original_count = len(patches)
    common = dict(patch_count=len(patches), patches_before_sampling=original_count, patch_boxes=boxes,
                  weights_sha256=policy["weights_sha256"], policy_version=policy["version"],
                  scope="Class vocabulary is in classes.json; unknown rocks require external validation")
    if not patches:
        return dict(status="unknown", prediction=None, candidate=None, top3=[], review_required=True,
                    review_reasons=["insufficient_texture_or_mask_coverage"], diagnostics={}, **common)
    scores, features = predict_with_features(model, patches, image_size=policy["image_size"])
    metrics = decision_metrics(scores, features, names, policy, reference_bank)
    independent = nonoverlapping_count(boxes)
    reasons = rejection_reasons(metrics, independent, policy)
    if names[metrics["best"]] in policy.get("review_only_classes", []):
        reasons.append("new_class_requires_review")
    def row(i):
        name = names[int(i)]
        return dict(class_id=name, name=classes[name]["name"], legend_id=classes[name]["legend_id"],
                    score=float(metrics["mean_scores"][i]))
    candidate = row(metrics["best"])
    diagnostics = {k: v for k, v in metrics.items() if k not in {"best", "order", "mean_scores"}}
    diagnostics["nonoverlapping_patch_count"] = independent
    return dict(status="unknown" if reasons else "classified", prediction=None if reasons else candidate,
                candidate=candidate, top3=[row(i) for i in metrics["order"][:3]], review_required=bool(reasons),
                review_reasons=reasons, diagnostics=diagnostics, **common)

class LayerClassifier:
    def __init__(self, root=ROOT, weights=None):
        root = Path(root)
        self.policy = json.loads((root/"decision_policy.json").read_text(encoding="utf-8"))
        checkpoint = Path(weights) if weights else root/self.policy["weights"]
        if sha256(checkpoint) != self.policy["weights_sha256"]:
            raise ValueError("Checkpoint changed: rebuild the reference bank and policy first")
        self.model = YOLO(checkpoint)
        self.classes = json.loads((root/"lithology/classes.json").read_text(encoding="utf-8"))
        reference = root/self.policy["reference_bank"]
        if sha256(reference) != self.policy["reference_bank_sha256"]:
            raise ValueError("Reference bank differs from the calibrated version")
        self.bank = ReferenceBank(reference, [self.model.names[i] for i in range(len(self.model.names))])
    def predict(self, image, mask=None):
        return classify_layer(self.model, image, self.classes, policy=self.policy, reference_bank=self.bank, mask=mask)
