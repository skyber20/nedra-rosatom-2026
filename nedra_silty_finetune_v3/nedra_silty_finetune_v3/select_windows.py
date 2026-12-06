"""Select fixed-frame preprocessing using ONLY audited TRAIN and VAL regions.

No checkpoint update. All candidate real banks contain TRAIN windows only.
The known legend prefix and old v4 bank stay identical in every candidate.
"""
import argparse,copy,csv,hashlib,json,sys,time
from dataclasses import asdict
from pathlib import Path
import numpy as np,torch
from PIL import Image
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);a=ap.parse_args();P=a.source.resolve();sys.path.insert(0,str(P));sys.path.insert(0,str(P/'baseline_v4'))
 from all_layers import AllLayersClassifier
 from lithology.evidence import predict_with_features
 from mask_support import seeded_component
 from windows import image_windows as old_windows
 from stable_windows import WindowConfig,extract_windows
 torch.set_num_threads(4);start=time.monotonic();(D/'work').mkdir(exist_ok=True)
 allspecs=json.loads((P/'real_data/annotations.json').read_text());specs=[s for s in allspecs if s['split'] in ['train','val'] and s['audit_status']!='quarantined'];assert len(specs)==47
 train=[s for s in specs if s['split']=='train'];val=[s for s in specs if s['split']=='val'];assert len(train)==38 and len(val)==9
 configs=[WindowConfig(stride_fraction=stride,min_coverage=.15) for stride in [1/6,.25,1/3]]
 protocol=dict(source_weights_sha256=sha(P/'model/weights.pt'),source_bank_sha256=sha(P/'model/references.npz'),annotations_sha256=sha(P/'real_data/annotations.json'),train_ids=[s['id'] for s in train],val_ids=[s['id'] for s in val],parameters=[asdict(c) for c in configs],selection='Maximize VAL macro class accuracy, VAL correct count, VAL mean original/audited frame Jaccard, then mean log true-class conditional score; ties earlier. Includes legacy baseline. Candidates with a missing TRAIN or VAL region are ineligible.',no_test_or_legacy_regions_used=True,weights_trained=False,candidate_reference_banks='Preserved source known-legend prefix + candidate TRAIN float16 features + preserved old v4 bank',window_change='Fixed native grid; mask only whitens pixels; no crop shrinking or rescaling; no class/glyph-type heuristics',prior_test_history='Test and legacy images/results have been inspected earlier. Final repeated checks will be development diagnostics, not independent benchmark.')
 protocol['implementation_sha256']=sha(D/'stable_windows.py');protocol['previous_train_val_experiment']='phase1/selection.json: coarser native grids lowered validation 9/9 -> 8/9 and were rejected'
 dump(D/'protocol.json',protocol);api=AllLayersClassifier();names=api.names;parts=api.parts
 with np.load(P/'model/references.npz',allow_pickle=False) as b:
  n=int(b['original_reference_count']);prefix={k:b[k][:n].copy() for k in ['features','labels','parts','entry_ids']}
 with np.load(P/'baseline_v4/model/texture_references.npz',allow_pickle=False) as b:basebank={k:b[k].copy() for k in ['features','labels']}
 # Cache only train/val features. No held-out file/label enters candidate tuning.
 with (P/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:oldrows=list(csv.DictReader(f))
 with np.load(P/'real_data/features.npz',allow_pickle=False) as old:
  old_features={r['sha256']:old['features'][i].copy() for i,r in enumerate(oldrows) if r['split'] in ['train','val']}
 images={s['id']:Image.open(P/s['image']).convert('RGB') for s in specs};masks={s['id']:seeded_component(Image.open(P/s['mask']),s['bbox']) for s in specs};cache=old_features.copy();history=[]
 def encode(entries):
  hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im,box in entries];missing={h:im for h,(im,box) in zip(hashes,entries) if h not in cache}
  ids=list(missing)
  for first in range(0,len(ids),32):
   block=ids[first:first+32];_,z=predict_with_features(api.model,[missing[h] for h in block]);cache.update(zip(block,z))
  return np.stack([cache[h] for h in hashes]) if hashes else np.empty((0,1280),np.float32)
 def score(candidate,features,stability):
  records=[]
  for s in val:
   z=features[s['id']]
   if not len(z):return None
   values,idx,entries,_=candidate.predict_features(z,s['legend_part']);mean=values.mean(0);pred=names[idx[int(mean.argmax())]];targetpos=idx.index(names.index(s['class_id']));records.append(dict(region=s['id'],target=s['class_id'],predicted=pred,correct=pred==s['class_id'],target_score=float(mean[targetpos]),windows=len(z),frame_jaccard=stability[s['id']]))
  macro=float(np.mean([np.mean([r['correct'] for r in records if r['target']==c]) for c in {r['target'] for r in records}]));correct=sum(r['correct'] for r in records);stable=float(np.mean([r['frame_jaccard'] for r in records]));log=float(np.mean([np.log(max(r['target_score'],1e-9)) for r in records]));return dict(correct=correct,total=len(records),macro_accuracy=macro,mean_frame_jaccard=stable,mean_log_true_class_score=log,selection_key=[macro,correct,stable,log],records=records)
 def jaccard(a,b):
  aa={tuple(box) for im,box in a};bb={tuple(box) for im,box in b};return len(aa&bb)/len(aa|bb) if aa|bb else 1.
 legacyfeatures={};stability={}
 for s in val:
  entries=old_windows(images[s['id']],masks[s['id']],dict(split='inference'));legacyfeatures[s['id']]=encode(entries);oldmask=seeded_component(Image.open(P/'audit/original_masks'/Path(s['mask']).name),s['audit_original']['bbox']);stability[s['id']]=jaccard(entries,old_windows(images[s['id']],oldmask,dict(split='inference')))
 baseline=score(api,legacyfeatures,stability);history.append(dict(id='legacy',parameters=None,validation=baseline));best=history[0];print('BASELINE',baseline['correct'],baseline['mean_frame_jaccard'],baseline['mean_log_true_class_score'],flush=True)
 for ci,cfg in enumerate(configs):
  features={};metadata=[];missing=[];stability={}
  for s in specs:
   entries=extract_windows(images[s['id']],masks[s['id']],cfg);features[s['id']]=encode(entries)
   if not entries:missing.append(s['id'])
   if s['split']=='train':
    for (im,box),z in zip(entries,features[s['id']]):metadata.append(dict(region=s['id'],entry=s['entry_id'],class_id=s['class_id'],part=s['legend_part'],feature=z))
   else:
    oldmask=seeded_component(Image.open(P/'audit/original_masks'/Path(s['mask']).name),s['audit_original']['bbox']);stability[s['id']]=jaccard(entries,extract_windows(images[s['id']],oldmask,cfg))
  if missing:
   entry=dict(id=f'stable_{ci}',parameters=asdict(cfg),validation=None,missing_regions=missing);history.append(entry);print('MISSING',ci,missing,flush=True);continue
  candidate=copy.copy(api);real=np.stack([m['feature'] for m in metadata]).astype(np.float16).astype(np.float32);candidate.ref_x=np.concatenate([prefix['features'].astype(np.float32),real,basebank['features']]);candidate.ref_y=np.r_[prefix['labels'],[names.index(m['class_id']) for m in metadata],basebank['labels']];candidate.ref_parts=np.r_[prefix['parts'],np.full(len(real),-1),np.full(len(basebank['labels']),-1)]
  vm=score(candidate,features,stability);entry=dict(id=f'stable_{ci}',parameters=asdict(cfg),validation=vm,train_windows=len(metadata));history.append(entry);print('CANDIDATE',ci,vm['correct'],'stability',round(vm['mean_frame_jaccard'],4),'log',round(vm['mean_log_true_class_score'],4),'train',len(metadata),flush=True)
  if tuple(vm['selection_key'])>tuple(best['validation']['selection_key']):best=entry
 dump(D/'selection.json',dict(protocol=protocol,baseline=history[0],history=history,best=best,elapsed_seconds=time.monotonic()-start,encoded_train_val_unique_images=len(cache),locked_without_held_out_scores=True))
 dump(D/'selection_lock.json',dict(selected_id=best['id'],parameters=best['parameters'],selection_sha256=sha(D/'selection.json'),protocol_sha256=sha(D/'protocol.json'),implementation_sha256=sha(D/'stable_windows.py'),source_weights_sha256=sha(P/'model/weights.pt'),source_bank_sha256=sha(P/'model/references.npz'),train_val_only=True))
 if best['parameters']:dump(D/'window_config.json',dict(version='stable_native_frames_v2',parameters=best['parameters'],selection='train/val only; see selection.json'))
 assert sha(P/'model/weights.pt')==protocol['source_weights_sha256'];assert sha(P/'model/references.npz')==protocol['source_bank_sha256'];print('LOCKED',best['id'],flush=True)
if __name__=='__main__':main()
