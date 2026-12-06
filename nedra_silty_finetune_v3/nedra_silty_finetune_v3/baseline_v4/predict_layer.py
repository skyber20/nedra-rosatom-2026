"""Classify a supplied layer mask using the same native windows used for fine-tuning."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from contextual import ContextConfig,prepare_context
from contextual.predictor import ContextLayerClassifier
from lithology.selective import classify_patches
from windows import CONTEXT_SIZE,image_windows

ROOT=Path(__file__).resolve().parent


class MaskLayerClassifier:
    def __init__(self,model_root=ROOT/"model"):
        self.adapter=ContextLayerClassifier(model_root=model_root,
            config=ContextConfig(target_size=CONTEXT_SIZE))

    def predict_on_sheet(self,sheet,bbox,layer_mask):
        # The seed must identify one valid component before additional contexts are sampled.
        prepared=prepare_context(sheet,bbox,layer_mask,self.adapter.config)
        if not prepared.ready:
            return self.adapter.predict_on_sheet(sheet,bbox,layer_mask)
        valid=np.asarray(layer_mask.convert("L"))>=128
        _,labels=cv2.connectedComponents(valid.astype(np.uint8),connectivity=8)
        l,t,r,b=bbox
        votes=np.bincount(labels[t:b,l:r].ravel())
        votes[0]=0
        component=int(votes.argmax())
        component_mask=Image.fromarray(((labels==component)*255).astype(np.uint8))
        entries=image_windows(sheet,component_mask,dict(split="inference"))
        patches=[a for a,_ in entries]
        boxes=[list(box) for _,box in entries]
        classifier=self.adapter.classifier
        result=classify_patches(classifier.model,patches,boxes,classifier.classes,
                               policy=classifier.policy,reference_bank=classifier.bank)
        result["patch_boxes_global"]=boxes
        result["context"]=dict(mode="multiple_contexts_in_seeded_component",
                               target_size=list(CONTEXT_SIZE),seed_bbox=bbox,
                               window_count=len(boxes),coordinate_frame="supplied sheet pixels")
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet",type=Path)
    parser.add_argument("regions",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--model-root",type=Path,default=ROOT/"model")
    args=parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new output file")
    torch.set_num_threads(4)
    cv2.setNumThreads(3)
    model=MaskLayerClassifier(args.model_root)
    regions=json.loads(args.regions.read_text(encoding="utf-8-sig"))
    output=[]
    with Image.open(args.sheet) as image:
        sheet=image.convert("RGB")
        for spec in regions:
            with Image.open(args.regions.parent/spec["layer_mask"]) as mask:
                result=model.predict_on_sheet(sheet,spec["bbox"],mask)
            output.append(dict(region=spec.get("region"),result=result))
    args.output.write_text(json.dumps(dict(regions=output),ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({row["region"]:dict(
        candidate=(row["result"]["candidate"] or {}).get("class_id"),
        prediction=(row["result"]["prediction"] or {}).get("class_id"),
        review_reasons=row["result"]["review_reasons"])
        for row in output},ensure_ascii=False))


if __name__=="__main__":
    main()
