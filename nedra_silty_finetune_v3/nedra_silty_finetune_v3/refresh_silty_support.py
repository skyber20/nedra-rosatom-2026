"""Rebuild native TRAIN reference support and metadata after head-only training."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def main():
 metadata=json.loads((ROOT/'real_data/features_meta.json').read_text())
 for p,h in metadata['files_sha256'].items():assert sha(ROOT/p)==h,p
 specs=json.loads((ROOT/'real_data/annotations.json').read_text());byid={s['id']:s for s in specs};catalog=json.loads((ROOT/'model/catalog.json').read_text());names=catalog['class_order'];parts=catalog['source_legend_parts']
 with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 with np.load(ROOT/'real_data/features.npz',allow_pickle=False) as z:assert list(z['files'])==[r['file'] for r in rows];features=z['features'].copy()
 tr=np.array([r['split']=='train' and byid[r['region']]['use_for_training'] and byid[r['region']]['audit_status']!='quarantined' for r in rows]);train=[r for r,t in zip(rows,tr) if t];assert all(r['legend_part']!='18118' for r in train);ids={r['region'] for r in train}
 expected=json.loads((ROOT/'history/known_legend_prefix.json').read_text())
 with np.load(ROOT/'model/references.npz',allow_pickle=False) as z:
  n=int(z['original_reference_count']);prefix={k:z[k][:n].copy() for k in ['features','labels','parts','entry_ids']}
 for k,h in expected['sha256'].items():assert hashlib.sha256(prefix[k].tobytes()).hexdigest()==h,k
 np.savez_compressed(ROOT/'model/references.npz',features=np.concatenate([prefix['features'],features[tr].astype(np.float16)]),labels=np.r_[prefix['labels'],[names.index(r['class_id']) for r in train]],parts=np.r_[prefix['parts'],np.full(len(train),-1)],entry_ids=np.r_[prefix['entry_ids'],[r['entry_id'] for r in train]],names=np.array(names),legend_parts=np.array(parts),original_reference_count=n,real_source_parts=np.array([r['legend_part'] for r in train]),real_region_ids=np.array([r['region'] for r in train]))
 for cid,c in catalog['classes'].items():
  for k in ['real_train_regions','real_train_windows','real_train_parent_groups','real_train_pdfs']:c.pop(k,None)
  c['origin']='v4' if cid in names[:8] else 'legend_only';support=[s for s in specs if s['id'] in ids and s['class_id']==cid]
  if support:c.update(origin='real_regions',real_train_regions=len(support),real_train_windows=sum(r['class_id']==cid for r in train),real_train_parent_groups=len({s['parent_group'] for s in support}),real_train_pdfs=sorted({s['legend_part'] for s in support}))
 catalog['version']='v4_clean_silty_finetune_03';dump(ROOT/'model/catalog.json',catalog)
 run=json.loads((ROOT/'training/silty/training.json').read_text());lock=json.loads((ROOT/'training/silty/selection_lock.json').read_text());digest=sha(ROOT/'model/weights.pt');assert digest==lock['checkpoint_sha256'];old=json.loads((ROOT/'history/stable_windows_v2/training/report.json').read_text())
 report=dict(version=catalog['version'],seed=6113,steps=80,selected_step=lock['step'],selected_arm=lock['arm'],classes=len(names),backbone_frozen=True,head_parameters_changed=lock['head_changed'],changed_rows=lock['changed_rows'],weights_sha256=digest,source_weights_sha256=sha(ROOT/'training/source_weights.pt'),base_weights_sha256=old['base_weights_sha256'],original_reference_count=n,real_train_windows=len(train),real_train_regions=len(ids),real_train_parent_groups=len({r['parent_group'] for r in train}),real_train_classes=len({r['class_id'] for r in train}),real_train_region_ids=sorted(ids),selected_strategy='head_finetuning_with_clean_real_silty_examples',validation=run['best']['validation'],full_experiment='training/silty/training.json',warnings=['Test/legacy were excluded from updates, support bank and checkpoint selection. Their images/results have been inspected previously, so repeated checks are development diagnostics.','New 41 native train regions come from only four parent groups/pages; they overlap and are not independent samples.','New validation has two regions/pages and was used for model selection.','Real labels remain provisional assistant legend matches.','The source symbols are training-related preservation checks, not independent validation.'])
 dump(ROOT/'training/report.json',report);scoring=json.loads((ROOT/'model/scoring.json').read_text());scoring.update(weights_sha256=digest,selection='Prior 0.5/0.5 mixture and temperature retained. Head selected using old/new VAL and training-related source-symbol preservation; no test selection.');dump(ROOT/'model/scoring.json',scoring)
 with (ROOT/'real_data/regions.csv').open('w',encoding='utf-8-sig',newline='') as f:
  fields=list(dict.fromkeys(k for s in specs for k in s));writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in s.items()} for s in specs)
 with (ROOT/'class_catalog.csv').open('w',encoding='utf-8-sig',newline='') as f:
  fields=['entry_id','parent_legend_id','class_id','legend_part','description','variant','requires_geometry','training_support','source_pdf','source_page'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:catalog['classes'][e['class_id']]['origin'] if k=='training_support' else e.get(k,'') for k in fields} for e in catalog['entries'])
 tracked=['model/weights.pt','model/references.npz','model/catalog.json','model/scoring.json','real_data/annotations.json','real_data/manifest.csv','real_data/features.npz','real_data/features_meta.json','stable_windows.py','window_config.json','mask_support.py','all_layers.py','new_data/annotations.json','new_data/label_lock.json','training/silty/selection_lock.json']
 dump(ROOT/'model/dataset_binding.json',dict(version=catalog['version'],files_sha256={p:sha(ROOT/p) for p in tracked},train_regions=len(ids),train_windows=len(train),known_legend_references=n,new_bank_entries=n+len(train),classes_with_this_dataset_train=len({r['class_id'] for r in train}),weights_trained=True,encoder_unchanged=True,head_changed_rows=lock['changed_rows'],new_clean_native_train_regions=41,new_clean_train_parent_groups=4))
 print('SUPPORT_READY',len(train),len(ids),len({r['class_id'] for r in train}),flush=True)
if __name__=='__main__':main()
