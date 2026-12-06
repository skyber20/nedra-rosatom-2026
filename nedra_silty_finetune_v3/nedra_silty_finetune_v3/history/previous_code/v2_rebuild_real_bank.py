"""Connect corrected mask-aware TRAIN features without changing model weights.

The known-legend prefix is preserved. The old real suffix is replaced entirely,
not appended to. Validation, test, quarantine and disallowed train records cannot
enter the new suffix. Run prepare_real.py first.
"""
import csv,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def main():
 catalog=json.loads((ROOT/'model/catalog.json').read_text());names=catalog['class_order'];parts=catalog['source_legend_parts'];specs=json.loads((ROOT/'real_data/annotations.json').read_text());byid={s['id']:s for s in specs};meta=json.loads((ROOT/'real_data/features_meta.json').read_text())
 for file,h in meta['files_sha256'].items():assert sha(ROOT/file)==h,('Stale features; run prepare_real.py',file)
 with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 with np.load(ROOT/'real_data/features.npz',allow_pickle=False) as f:
  assert list(f['files'])==[r['file'] for r in rows];features=f['features'].copy()
 assert np.isfinite(features).all();np.testing.assert_allclose(np.linalg.norm(features,axis=1),1,atol=1e-5)
 train=np.array([r['split']=='train' and byid[r['region']].get('use_for_training',False) and byid[r['region']].get('audit_status')!='quarantined' for r in rows]);trainrows=[r for r,t in zip(rows,train) if t];trainids={r['region'] for r in trainrows};expected={s['id'] for s in specs if s['split']=='train' and s.get('use_for_training',False) and s.get('audit_status')!='quarantined'};assert trainids==expected
 assert train.any() and not any(r['legend_part']=='18118' for r in trainrows)
 for r in trainrows:
  s=byid[r['region']];assert r['class_id']==s['class_id'] and r['entry_id']==s['entry_id'];assert s['split']=='train'
 history=ROOT/'history';source=ROOT/'model/references.npz'
 with np.load(source,allow_pickle=False) as z:
  n=int(z['original_reference_count']);assert list(z['names'])==names;assert list(z['legend_parts'])==parts;prefix={k:z[k][:n].copy() for k in ['features','labels','parts','entry_ids']}
 expected=json.loads((history/'known_legend_prefix.json').read_text())
 for k,h in expected['sha256'].items():assert hashlib.sha256(prefix[k].tobytes()).hexdigest()==h,k
 assert n==sum(1 for r in csv.DictReader((ROOT/'dataset/manifest.csv').open(encoding='utf-8-sig')) if r['split']=='train')
 assert np.all(prefix['parts']>=0),'Known-legend prefix must contain no real global entries'
 for cid,v in catalog['classes'].items():
  for key in ['real_train_regions','real_train_pdfs','real_train_parent_groups','real_train_windows']:v.pop(key,None)
  v['origin']='v4' if cid in names[:8] else 'legend_only'
  support=[s for s in specs if s['id'] in trainids and s['class_id']==cid]
  if support:v.update(origin='real_regions',real_train_regions=len(support),real_train_pdfs=sorted({s['legend_part'] for s in support}),real_train_parent_groups=len({s['parent_group'] for s in support}),real_train_windows=sum(r['class_id']==cid for r in trainrows))
 catalog['version']='v4_stable_native_windows_02';dump(ROOT/'model/catalog.json',catalog)
 fields=['entry_id','parent_legend_id','class_id','legend_part','description','variant','requires_geometry','training_support','source_pdf','source_page']
 with (ROOT/'class_catalog.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for e in catalog['entries']:writer.writerow({k:catalog['classes'][e['class_id']]['origin'] if k=='training_support' else e.get(k,'') for k in fields})
 np.savez_compressed(ROOT/'model/references.npz',features=np.concatenate([prefix['features'],features[train].astype(np.float16)]),labels=np.r_[prefix['labels'],[names.index(r['class_id']) for r in trainrows]],parts=np.r_[prefix['parts'],np.full(len(trainrows),-1)],entry_ids=np.r_[prefix['entry_ids'],[r['entry_id'] for r in trainrows]],names=np.array(names),legend_parts=np.array(parts),original_reference_count=n,real_source_parts=np.array([r['legend_part'] for r in trainrows]),real_region_ids=np.array([r['region'] for r in trainrows]))
 previous=json.loads((history/'masks_connected_v1_training_report.json').read_text());weights_sha=sha(ROOT/'model/weights.pt');assert weights_sha==previous['weights_sha256']
 report=dict(version=catalog['version'],steps=0,selected_step=0,classes=len(names),backbone_frozen=True,head_parameters_changed=False,weights_sha256=weights_sha,base_weights_sha256=previous['base_weights_sha256'],previous_weights_sha256=weights_sha,original_reference_count=n,real_train_windows=len(trainrows),real_train_regions=len(trainids),real_train_parent_groups=len({r['parent_group'] for r in trainrows}),real_train_classes=len({r['class_id'] for r in trainrows}),real_train_region_ids=sorted(trainids),selected_strategy='corrected_mask_train_reference_bank_with_unchanged_weights',validation={'status':'not_evaluated_after_mask_connection'},history=[],historical_training_report='history/masks_connected_v1_training_report.json',fresh_test_pages=previous.get('fresh_test_pages'),reserved_real_test_pdf='18118',warnings=['No new training or accuracy evaluation in this connection stage.','Only explicitly permitted active train rows enter the new real reference suffix.','The known-legend prefix includes supplied legends, including test PDF legends.','Corrected masks are support masks inside crops, not full geological layer masks.','Audit images have been inspected. A later paired check on retained cases is a development diagnostic, not an unseen benchmark.'])
 dump(ROOT/'training/report.json',report)
 scoring=json.loads((ROOT/'model/scoring.json').read_text());assert scoring['weights_sha256']==weights_sha;scoring['selection']='Previous mixing retained unchanged. Reference bank rebuilt from corrected train masks; no new calibration or accuracy estimate.';dump(ROOT/'model/scoring.json',scoring)
 keep=['model/weights.pt','model/references.npz','model/catalog.json','model/scoring.json','real_data/annotations.json','real_data/manifest.csv','real_data/features.npz','real_data/features_meta.json','mask_support.py','stable_windows.py','window_config.json','baseline_v4/windows.py','all_layers.py']
 binding=dict(version=catalog['version'],files_sha256={p:sha(ROOT/p) for p in keep},train_regions=len(trainids),train_windows=len(trainrows),known_legend_references=n,new_bank_entries=n+len(trainrows),classes_with_this_dataset_train=len({r['class_id'] for r in trainrows}),weights_unchanged=True,accuracy_evaluation_run=False)
 dump(ROOT/'model/dataset_binding.json',binding);print(json.dumps({k:v for k,v in binding.items() if k!='files_sha256'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
