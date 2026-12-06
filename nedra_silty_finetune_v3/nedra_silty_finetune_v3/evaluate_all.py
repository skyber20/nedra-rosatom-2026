"""Regression and real-region checks. Augmentation diagnostics are reported separately."""
import csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from all_layers import AllLayersClassifier,ROOT
from lithology.evidence import predict_with_features
from lithology.preprocessing import normalize_patch
from prepare_all import dump

def main():
    torch.set_num_threads(4);api=AllLayersClassifier();base=api.root/'baseline_v4'
    from ultralytics import YOLO
    original=YOLO(base/'model/weights/lithology.pt')
    old=json.loads((base/'baseline_package/evaluation/v2_rectangle_diagnostic.json').read_text())['records']
    controls={}
    for variant in ('before','expanded'):
        images=[]
        for row in old:
            rel=row['before_image'] if variant=='before' else row['default_rectangle']['image'];images.append(normalize_patch(Image.open(base/'baseline_package/evaluation'/rel)))
        probs,features=predict_with_features(original,images)
        # Historical source provenance is incomplete; expanded competition uses legend 2 as a diagnostic only.
        scores,indices,_,_=api.predict_features(features,'2')
        preds=[api.names[indices[i]] for i in scores.argmax(1)];basepred=[original.names[i] for i in probs.argmax(1)]
        records=[dict(id=r['id'],target=r['target'],v4=basepred[i],expanded_legend2=preds[i]) for i,r in enumerate(old)]
        controls[variant]=dict(total=len(old),v4_correct=sum(r['v4']==r['target'] for r in records),expanded_correct=sum(r['expanded_legend2']==r['target'] for r in records),warning='Legend 2 assumed; original control sources cannot all be assigned independently. Correlated historical controls.')
        dump(ROOT/'results'/f'old_{variant}.json',records)
    specs=json.loads((base/'regions.json').read_text());manifest=list(csv.DictReader((base/'data_final/manifest.csv').open(encoding='utf-8-sig')));regions=[]
    for s in specs:
        if s['split'] not in ('val','test'):continue
        rows=[r for r in manifest if r['region']==s['id']];images=[Image.open(base/'data_final'/r['file']).convert('RGB') for r in rows];boxes=[json.loads(r['bbox']) for r in rows]
        result=api._predict(images,boxes,s['group']);c=result['candidate'] or {}
        regions.append(dict(region=s['id'],split=s['split'],legend_part=s['group'],target=s['class_id'],correct=c.get('class_id')==s['class_id'],result=result));print(s['id'],s['class_id'],c.get('class_id'),flush=True)
    dump(ROOT/'results/real_regions.json',regions)
    summary=dict(controls=controls,real_regions=dict(total=len(regions),candidate_correct=sum(r['correct'] for r in regions),records=[dict(region=r['region'],target=r['target'],candidate=(r['result']['candidate'] or {}).get('class_id'),correct=r['correct']) for r in regions]),
        warning='Only pre-existing annotated old-class regions are evaluated here. This does not measure real-section accuracy for the newly added classes.')
    dump(ROOT/'results/summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
