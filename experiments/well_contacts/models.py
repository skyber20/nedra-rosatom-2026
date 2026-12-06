"""Same native windows and blending; architecture-specific input normalization."""
from __future__ import annotations

import numpy as np
import pickle
import torch
from torch.nn import functional as F

from experiments.synthetic_contacts.model import ContactNet


SINGLE_CONTACT_LOGIT = {"unet", "segformer-b2"}


def load_model(kind, checkpoint, device="cpu"):
    if kind == "unet":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ContactNet(state["base"])
        model.load_state_dict(state["state_dict"], strict=True)
    elif kind == "segformer-b2":
        from experiments.well_contacts.segformer import from_config

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("kind") != kind:
            raise ValueError("Checkpoint architecture differs from requested kind")
        model = from_config(state["config"])
        model.load_state_dict(state["state_dict"], strict=True)
    elif kind == "yolo":
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:
            state = None
        if isinstance(state, dict) and state.get("format") == "well-contacts/common-v1":
            if state["kind"] != kind:
                raise ValueError("Checkpoint architecture differs from requested kind")
            from ultralytics.nn.tasks import SemanticSegmentationModel
            model = SemanticSegmentationModel(state["config"]["yaml"], ch=3, nc=2, verbose=False)
            model.load_state_dict(state["state_dict"], strict=True)
        else:
            from ultralytics import YOLO
            model = YOLO(str(checkpoint), task="semantic").model
    else:
        raise ValueError("Expected unet, yolo or segformer-b2")
    model.to(device).eval()
    return model


@torch.inference_mode()
def predict(model, kind, rgb, device="cpu", tile=256, stride=192, batch_size=8):
    if tile % 32 or not 0 < stride <= tile:
        raise ValueError("Expected the common multiple-of-32 tile and a valid stride")
    h0, w0 = rgb.shape[:2]
    rgb = np.pad(rgb, ((0, max(0, tile-h0)), (0, max(0, tile-w0)), (0, 0)), mode="edge")
    h, w = rgb.shape[:2]
    pos = lambda n: sorted(set(range(0, n-tile+1, stride)) | {n-tile})
    windows = [(y, x) for y in pos(h) for x in pos(w)]
    total, count = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    weight = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), .01).astype(np.float32)
    for start in range(0, len(windows), batch_size):
        batch = windows[start:start+batch_size]
        pixels = np.stack([rgb[y:y+tile, x:x+tile] for y, x in batch])
        inputs = torch.from_numpy(np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))).to(device).float()
        logits = model(inputs/127.5-1 if kind == "unet" else inputs/255.)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if logits.ndim != 4 or logits.shape[1] != (1 if kind in SINGLE_CONTACT_LOGIT else 2):
            raise ValueError("Unexpected contact model output")
        logits = F.interpolate(logits.float(), (tile, tile), mode="bilinear", align_corners=False)
        prob = (logits.sigmoid()[:, 0] if kind in SINGLE_CONTACT_LOGIT else logits.softmax(1)[:, 1]).cpu().numpy()
        if not np.isfinite(prob).all():
            raise ValueError("Nonfinite probabilities")
        for (y, x), p in zip(batch, prob):
            total[y:y+tile, x:x+tile] += p*weight
            count[y:y+tile, x:x+tile] += weight
    return (total/count)[:h0, :w0]
