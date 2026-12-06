"""Load the immutable pre-finetuning model/support for reproducible comparisons."""
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from all_layers import AllLayersClassifier
ROOT=Path(__file__).resolve().parent
def load_source_api():
 api=AllLayersClassifier();api.weights=ROOT/'training/source_weights.pt';api.model=YOLO(api.weights);api.weight=api.model.model.model[-1].linear.weight.detach().cpu().numpy().copy();api.bias=api.model.model.model[-1].linear.bias.detach().cpu().numpy().copy()
 with np.load(ROOT/'history/stable_windows_v2/model/references.npz',allow_pickle=False) as b:api.ref_x=b['features'].astype(np.float32);api.ref_y=b['labels'].copy();api.ref_parts=b['parts'].copy()
 with np.load(ROOT/'baseline_v4/model/texture_references.npz',allow_pickle=False) as b:api.ref_x=np.concatenate([api.ref_x,b['features']]);api.ref_y=np.r_[api.ref_y,b['labels']];api.ref_parts=np.r_[api.ref_parts,np.full(len(b['labels']),-1)]
 return api
