"""Verify mask-aware cache/bank binding and smoke-test two TRAIN interfaces.

This command does not run field accuracy evaluation or train any parameters.
"""
import csv,hashlib,json
from pathlib import Path
import numpy as np,torch
from PIL import Image
from all_layers import AllLayersClassifier
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(4);binding=json.loads((ROOT/'model/dataset_binding.json').read_text());meta=json.loads((ROOT/'real_data/features_meta.json').read_text());plan=json.loads((ROOT/'field_plan.json').read_text())
 for record in [binding,meta]:
  for file,h in record['files_sha256'].items():assert sha(ROOT/file)==h,file
 assert sha(ROOT/'model/dataset_binding.json')==plan['binding_sha256'];assert sha(ROOT/'real_data/annotations.json')==plan['annotations_sha256']
 for r in plan['regions']:
  for file,h in r['sha256'].items():assert sha(ROOT/file)==h,file
 P=ROOT/'history/pre_mask_audit'
 with (P/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:oldrows=list(csv.DictReader(f))
 with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 with np.load(P/'real_data/features.npz',allow_pickle=False) as a,np.load(ROOT/'real_data/features.npz',allow_pickle=False) as b:
  old={r['sha256']:i for i,r in enumerate(oldrows)};pairs=[(old[r['sha256']],i) for i,r in enumerate(rows) if r['sha256'] in old];x=np.stack([a['features'][i] for i,j in pairs]);y=np.stack([b['features'][j] for i,j in pairs]);cos=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1));assert float(cos.min())>.99999
  compatibility=dict(identical_pixel_windows=len(pairs),minimum_cosine=float(cos.min()),mean_cosine=float(cos.mean()),maximum_absolute_difference=float(np.max(abs(x-y))),note='Numerical encoder compatibility, not classification accuracy')
 specs=json.loads((ROOT/'real_data/annotations.json').read_text());api=AllLayersClassifier();smoke=[]
 for rid in ['R002_18108_p003','D023_17363_p008']:
  s=next(s for s in specs if s['id']==rid);assert s['split']=='train' and s['use_for_training'];r=api.predict_on_sheet(Image.open(ROOT/s['image']).convert('RGB'),s['bbox'],Image.open(ROOT/s['mask']),s['legend_part']);assert r['candidate'] is not None and r['prediction'] is None and r['review_required'];smoke.append(dict(region=rid,purpose='TRAIN runtime smoke only',result=r))
 (ROOT/'connection_smoke.json').write_text(json.dumps(smoke,ensure_ascii=False,indent=2));(ROOT/'feature_compatibility.json').write_text(json.dumps(compatibility,ensure_ascii=False,indent=2))
 result=dict(dataset_version=binding['version'],catalog_classes=len(api.names),catalog_variants=len(api.catalog['entries']),original_legend_rows=len({e['parent_legend_id'] for e in api.catalog['entries']}),inventory_regions=len(specs),active_regions=sum(s['audit_status']!='quarantined' for s in specs),quarantined_regions=sum(s['audit_status']=='quarantined' for s in specs),windows=len(rows),train_regions=binding['train_regions'],train_windows=binding['train_windows'],new_bank_entries=binding['new_bank_entries'],known_legend_prefix=binding['known_legend_references'],weights_unchanged=True,weights_sha256=sha(ROOT/'model/weights.pt'),reference_bank_sha256=sha(ROOT/'model/references.npz'),features_rebuilt_for_current_masks=True,train_only_reference_bank=True,corrected_basalt_entry='F17363_01_v3',frozen_future_nontrain_cases=len(plan['regions']),future_field_accuracy_run=False,model_training_run=False,runtime_train_smoke_cases=len(smoke),cache_compatibility=compatibility)
 (ROOT/'connection_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
