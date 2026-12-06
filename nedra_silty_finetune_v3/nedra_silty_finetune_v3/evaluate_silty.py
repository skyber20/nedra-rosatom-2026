"""Post-lock comparison: old pipeline, bank-only update, selected trained head.

Frozen encoder features are shared; a reference sanity check is training-related,
not an independent benchmark. No configuration is chosen using these results.
"""
import copy,csv,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'baseline_v4'))
from ultralytics import YOLO
from all_layers import AllLayersClassifier
from source_baseline import load_source_api
from lithology.evidence import predict_with_features
from lithology.preprocessing import normalize_patch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def main():
 torch.set_num_threads(4);out=ROOT/'training/silty';lock=json.loads((out/'selection_lock.json').read_text());checkpoint=out/'selected_head.pt';assert sha(checkpoint)==lock['checkpoint_sha256'];api=load_source_api();selected=YOLO(checkpoint);oldstate=api.model.model.state_dict();newstate=selected.model.state_dict()
 for k,a in oldstate.items():
  if '.linear.' not in k:assert torch.equal(a,newstate[k]),k
 with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 with np.load(ROOT/'real_data/features.npz',allow_pickle=False) as z:assert list(z['files'])==[r['file'] for r in rows];features=z['features'].copy()
 specs=json.loads((ROOT/'real_data/annotations.json').read_text());byid={s['id']:s for s in specs};train=[i for i,r in enumerate(rows) if r['split']=='train' and byid[r['region']]['use_for_training']];assert not any(rows[i]['legend_part']=='18118' for i in train)
 with np.load(ROOT/'model/references.npz',allow_pickle=False) as z:n=int(z['original_reference_count']);prefix={k:z[k][:n].copy() for k in ['features','labels','parts']}
 with np.load(ROOT/'baseline_v4/model/texture_references.npz',allow_pickle=False) as z:old8={k:z[k].copy() for k in ['features','labels']}
 expanded=copy.copy(api);expanded.ref_x=np.concatenate([prefix['features'].astype(np.float32),features[train].astype(np.float16).astype(np.float32),old8['features']]);expanded.ref_y=np.r_[prefix['labels'],[api.names.index(rows[i]['class_id']) for i in train],old8['labels']];expanded.ref_parts=np.r_[prefix['parts'],np.full(len(train),-1),np.full(len(old8['labels']),-1)];trained=copy.copy(expanded);trained.weight=selected.model.model[-1].linear.weight.detach().numpy().copy();trained.bias=selected.model.model[-1].linear.bias.detach().numpy().copy()
 models={'previous':api,'bank_only':expanded,'trained':trained};cases=[s for s in specs if s['split'] in ['val','test','legacy_test'] and s['audit_status']!='quarantined'];report={}
 def prediction(model,z,part,geometry='layer'):
  scores,indices,entries,_=model.predict_features(z,part,geometry);mean=scores.mean(0);order=np.argsort(mean)[::-1]
  def row(j):
   cid=model.names[indices[int(j)]];e=next(e for e in entries if e['class_id']==cid);return dict(class_id=cid,name=e['description'],entry_id=e['entry_id'],score=float(mean[j]))
  return dict(candidate=row(order[0]),top3=[row(j) for j in order[:3]],window_count=len(z),review_required=True)
 for name,model in models.items():
  records=[]
  for s in cases:
   ids=[i for i,r in enumerate(rows) if r['region']==s['id']];assert ids;result=prediction(model,features[ids],s['legend_part']);group='new_target_val' if s.get('batch')=='clean_silty_v3' else 'old_val' if s['split']=='val' else s['split'];records.append(dict(region=s['id'],group=group,target=s['class_id'],target_name=s['name'],correct=result['candidate']['class_id']==s['class_id'],result=result))
  summary={g:dict(correct=sum(r['correct'] for r in records if r['group']==g),total=sum(r['group']==g for r in records)) for g in sorted({r['group'] for r in records})};report[name]=dict(summary=summary,records=records);print(name,summary,flush=True)
 # Known source symbols generated the synthetic reference prefix: sanity only.
 entries=api.catalog['entries'];images=[normalize_patch(Image.open(ROOT/e['symbol']).convert('RGB')) for e in entries];zf=[]
 for first in range(0,len(images),32):_,z=predict_with_features(api.model,images[first:first+32]);zf.append(z)
 zf=np.concatenate(zf);sanity={}
 for name,model in models.items():
  rec=[]
  for i,e in enumerate(entries):
   result=prediction(model,zf[i:i+1],e['legend_part'],'linear_feature' if e['requires_geometry'] else 'layer');rec.append(dict(entry=e['entry_id'],target=e['class_id'],predicted=result['candidate']['class_id'],correct=result['candidate']['class_id']==e['class_id']))
  sanity[name]=dict(correct=sum(r['correct'] for r in rec),total=len(rec),records=rec)
 dump(ROOT/'results/silty_comparison.json',dict(models=report,known_reference_sanity=sanity,selection_lock_sha256=sha(out/'selection_lock.json'),model_weights_sha256=sha(checkpoint),source_weights_sha256=sha(api.weights),encoder_unchanged=True,post_selection_only=True,test_previously_seen=True,new_validation_used_for_selection=True,new_train_sources=json.loads((ROOT/'new_data/label_lock.json').read_text())['train_sources'],new_validation_pages=[30,35],all_results_require_review=True))
 print('KNOWN_REFERENCES',{k:(v['correct'],v['total']) for k,v in sanity.items()},flush=True)
if __name__=='__main__':main()
