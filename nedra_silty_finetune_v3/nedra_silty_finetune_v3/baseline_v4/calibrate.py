"""Rebuild the feature bank and distance policy for the fixed eight-class candidate."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from lithology.evidence import sha256

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"weights").mkdir()
    (args.output/"lithology").mkdir()
    model=args.output/"weights/lithology.pt"
    shutil.copyfile(args.trained/"lithology.pt",model)
    with np.load(args.trained/"head_features.npz",allow_pickle=False) as d:
        old_x=d["old_features"];old_y=d["old_labels"];old_paths=d["old_paths"];old_val=d["old_val"]
        new_x=d["new_features"];new_y=d["new_labels"];new_train=d["new_train"];names=d["names"]
    records=json.loads((args.trained/"training.json").read_text())["new_cases"]
    features=np.concatenate([old_x[~old_val],new_x[new_train]])
    labels=np.concatenate([old_y[~old_val],new_y[new_train]])
    paths=np.concatenate([old_paths[~old_val],np.array([r["file"] for r,t in zip(records,new_train) if t])])
    val_x=np.concatenate([old_x[old_val],new_x[~new_train]])
    val_y=np.concatenate([old_y[old_val],new_y[~new_train]])
    limits={};sources={}
    for i,name in enumerate(names):
        members=features[labels==i]
        validation=val_x[val_y==i]
        if len(validation):
            distances=1-np.clip(validation@members.T,-1,1).max(axis=1)
            sources[str(name)]=dict(method="validation_95th_percentile_plus_0.02",examples=len(validation))
        else:
            sim=np.clip(members@members.T,-1,1)
            np.fill_diagonal(sim,-1)
            distances=1-sim.max(axis=1)
            sources[str(name)]=dict(method="train_leave_one_out_95th_percentile_plus_0.02",examples=len(members))
        limits[str(name)]=float(np.quantile(distances,.95)+.02)
    bank=args.output/"texture_references.npz"
    np.savez_compressed(bank,features=features,labels=labels,paths=paths,names=names)
    original=json.loads((ROOT/"weights/source_policy.json").read_text())
    policy={**original,"version":"4.0-matched-windows",
        "weights_sha256":sha256(model),"reference_bank_sha256":sha256(bank),
        "class_distance_limits":limits,"review_only_classes":["tuff_coarse","granite_leucocratic"],
        "calibration":"Correlated held-out source-bank features and mask-aware PDF18118 windows. Granite uses train LOO.",
        "validation_warning":"Old bank validation is correlated. PDF17435 not used for head training or distance calibration. Historical backbone training pages unknown.",
        "distance_limit_sources":sources}
    (args.output/"decision_policy.json").write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding="utf-8")
    classes=json.loads((ROOT/"classes_next.json").read_text())
    classes["tuff_coarse"]["legend_id"]="P2_03"
    classes["granite_leucocratic"]["legend_id"]="P2_27"
    (args.output/"lithology/classes.json").write_text(json.dumps(classes,ensure_ascii=False,indent=2),encoding="utf-8")
    print("bank",len(features),"limits",limits)


if __name__=="__main__":
    main()
