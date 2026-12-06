"""Train an eight-class YOLO head with frozen image features and replay from the existing feature bank."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

from lithology.evidence import predict_with_features, sha256
from model_layers import NormalizedLinear

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--data", type=Path, default=ROOT/"data_final")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(17)
    torch.set_num_threads(4)
    source = YOLO(ROOT/"weights/source_six_classes.pt")
    names = list(source.names.values()) + ["tuff_coarse", "granite_leucocratic"]
    with np.load(ROOT/"weights/source_bank.npz", allow_pickle=False) as data:
        if list(data["names"]) != names[:6]:
            raise ValueError("Source bank class order differs from checkpoint")
        old_x = data["features"].copy()
        old_y = data["labels"].copy()
        old_paths = data["paths"].copy()
    old_x /= np.maximum(np.linalg.norm(old_x, axis=1, keepdims=True), 1e-12)

    rows = list(csv.DictReader((args.data/"manifest.csv").open(encoding="utf-8-sig")))
    selected = [r for r in rows if r["split"] in ("train","val")]
    images = []
    for row in selected:
        with Image.open(args.data/row["file"]) as image:
            images.append(image.convert("RGB").copy())
    _, new_x = predict_with_features(source, images)
    new_y = np.array([names.index(r["class_id"]) for r in selected])
    new_train = np.array([r["split"]=="train" for r in selected])
    # This split is a correlated feature-bank diagnostic, not an independent old-class validation.
    old_val = np.array([int(hashlib.sha256(p.encode()).hexdigest()[:8],16)%5==0 for p in old_paths])
    x = np.concatenate([old_x[~old_val], new_x[new_train]])
    y = np.concatenate([old_y[~old_val], new_y[new_train]])
    val_x = np.concatenate([old_x[old_val],new_x[~new_train]])
    val_y = np.concatenate([old_y[old_val],new_y[~new_train]])
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    head = NormalizedLinear(1280,len(names))
    # Fit a new linear boundary on fixed visual features. All eight labels participate in each update.
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    counts = np.bincount(y,minlength=len(names))
    if (counts==0).any():
        raise ValueError("Missing training class")
    weights = torch.tensor(len(y)/(len(names)*counts),dtype=torch.float32)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.03, weight_decay=.001)
    history = []
    for step in range(1,args.steps+1):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(x_t),y_t,weight=weights)
        loss.backward()
        optimizer.step()
        if step==1 or step%50==0:
            with torch.no_grad():
                logits = head(torch.from_numpy(val_x))
                predicted = logits.argmax(dim=1).numpy()
                accuracy = float((predicted==val_y).mean())
            history.append(dict(step=step,train_loss=float(loss.detach()),mixed_val_accuracy=accuracy))
            print(history[-1],flush=True)

    np.savez_compressed(args.output/"head_features.npz",
        old_features=old_x,old_labels=old_y,old_paths=old_paths,old_val=old_val,
        new_features=new_x,new_labels=new_y,new_train=new_train,names=np.array(names))
    # Checkpoint must carry the new layer. The backbone stays byte-for-byte identical in parameter values.
    original_backbone = {k:v.clone() for k,v in source.model.state_dict().items() if ".linear." not in k}
    source.model.model[-1].linear = head
    source.model.names = dict(enumerate(names))
    source.model.yaml["nc"] = len(names)
    source.model.args["task"] = "classify"
    for k,v in original_backbone.items():
        assert torch.equal(v, source.model.state_dict()[k]), k
    torch.save(dict(model=deepcopy(source.model).float(), train_args={"task":"classify","imgsz":256},
                    training_stage="normalized classifier head; frozen YOLO features"),
               args.output/"lithology.pt")
    with torch.no_grad():
        expected = head(torch.from_numpy(new_x)).softmax(dim=1).numpy()
    reloaded = YOLO(args.output/"lithology.pt")
    actual, _ = predict_with_features(reloaded, images)
    # Preserve float32 parameters so replay features and reloaded inference stay aligned.
    if not np.allclose(expected, actual, atol=.003, rtol=.01):
        raise ValueError("Reloaded classification scores differ")
    (args.output/"training.json").write_text(json.dumps(dict(seed=17,steps=args.steps,
        train_counts=dict(zip(names,counts.tolist())),new_cases=selected,
        excluded=[],validation_note="Old feature split is correlated. New windows share parent regions; PDF17435 is held out from new-head training and calibration.",
        backbone_frozen=True,source_sha256=sha256(ROOT/"weights/source_six_classes.pt"),
        history=history),ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(args.output/"new_predictions.npz",predictions=actual,features=new_x,
                       labels=new_y,train=new_train)
    print("SAVED", args.output/"lithology.pt")


if __name__ == "__main__":
    main()
