"""Choose optional head/reference mixing on correlated synthetic validation ONLY."""
import csv,json
import numpy as np
import torch
from all_layers import AllLayersClassifier,ROOT
from prepare_all import dump

def softmax(x):
    e=np.exp(x-x.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

def main():
    torch.set_num_threads(4);api=AllLayersClassifier(reference_assist=False)
    rows=list(csv.DictReader((ROOT/'dataset/manifest.csv').open(encoding='utf-8-sig')))
    features=np.load(ROOT/'training/features.npz',allow_pickle=False)['features']
    entries={e['entry_id']:e for e in api.catalog['entries']};parts=np.array([r['legend_part'] for r in rows]);geometry=np.array([entries[r['entry_id']]['requires_geometry'] for r in rows]);split=np.array([r['split'] for r in rows]);labels=np.array([api.names.index(r['class_id']) for r in rows])
    observations=[]
    for part in api.parts:
        for linear in (False,True):
            use=(parts==part)&(geometry==linear)&(split!='train')
            if not use.any():continue
            x=features[use];scores,indices,_,_=api.predict_features(x,part,'linear_feature' if linear else 'layer');sim=api.reference_similarity(x,part,indices)
            observations.append(dict(use=use,scores=scores,similarity=sim,indices=np.array(indices),target=labels[use],val=(split[use]=='synthetic_val')))
    def metric(a,t,validation):
        correct=total=0
        for o in observations:
            s=a*o['scores']+(1-a)*softmax(o['similarity']/t);pred=o['indices'][s.argmax(1)];use=o['val'] if validation else ~o['val'];correct+=int((pred[use]==o['target'][use]).sum());total+=int(use.sum())
        return correct/total,correct,total
    grid=[dict(head_weight=a,reference_temperature=t,synthetic_val_accuracy=metric(a,t,True)[0]) for a in [1.,.85,.7,.5] for t in [.01,.02,.04]]
    # Prefer the trained head in ties. The untouched synthetic test is examined only after selection.
    chosen=max(grid,key=lambda r:(r['synthetic_val_accuracy'],r['head_weight']))
    a=chosen['head_weight'];t=chosen['reference_temperature'];pure_val=metric(1,t,True);pure_test=metric(1,t,False);combined_test=metric(a,t,False)
    config=dict(**chosen,weights_sha256=api.report['weights_sha256'],selection='Synthetic validation only; geometry supplied from catalog. No real-check regions used.',warning='Both synthetic splits share the training legend parents. Not independent section accuracy.')
    dump(ROOT/'model/scoring.json',config)
    dump(ROOT/'results/reference_calibration.json',dict(selected=config,search=grid,pure_head_synthetic_val=pure_val[0],pure_head_synthetic_test=pure_test[0],assisted_synthetic_test=combined_test[0],synthetic_test_total=combined_test[2]))
    print(json.dumps(dict(selected=config,pure_head_test=pure_test[0],assisted_test=combined_test[0]),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
