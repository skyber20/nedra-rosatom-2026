"""Frozen-encoder head adaptation with clean real silty-sand examples.

Two predeclared arms: target row only, then full classification head.
Only TRAIN data update weights/reference support; selection uses old nine VAL
regions plus two new VAL regions from separate pages. Test is never scored here.
"""
import copy,csv,hashlib,json,random,sys,time
from collections import Counter
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image,ImageEnhance
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline_v4'))
from ultralytics import YOLO
from all_layers import AllLayersClassifier
from source_baseline import load_source_api
from lithology.evidence import predict_with_features
from lithology.preprocessing import normalize_patch
TARGET='rock_c111f43faa'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def main():
 start=time.monotonic();torch.set_num_threads(4);torch.manual_seed(6113);random.seed(6113);out=ROOT/'training/silty';out.mkdir(parents=True,exist_ok=True)
 lock=json.loads((ROOT/'new_data/label_lock.json').read_text());assert sha(ROOT/'new_data/annotations.json')==lock['annotations_sha256'];assert sha(ROOT/'new_data/parents.json')==lock['parents_sha256']
 source=ROOT/'training/source_weights.pt';source_sha=sha(source);api=load_source_api();assert sha(api.weights)==source_sha;names=api.names;parts=api.parts;K=len(names);target=names.index(TARGET);catalog=api.catalog;entrymap={e['entry_id']:e for e in catalog['entries']}
 allowed=np.zeros((len(parts)*2,K),bool)
 for e in catalog['entries']:allowed[parts.index(e['legend_part'])*2+int(e['requires_geometry']),names.index(e['class_id'])]=True
 specs=json.loads((ROOT/'real_data/annotations.json').read_text());byid={s['id']:s for s in specs};oldval=[s for s in specs if s['split']=='val' and s.get('batch')!='clean_silty_v3' and s['audit_status']!='quarantined'];newval=[s for s in specs if s['split']=='val' and s.get('batch')=='clean_silty_v3' and s['audit_status']!='quarantined'];assert len(oldval)==9 and len(newval)==2
 with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 with np.load(ROOT/'real_data/features.npz',allow_pickle=False) as z:assert list(z['files'])==[r['file'] for r in rows];rx=z['features'].copy()
 trainids=[i for i,r in enumerate(rows) if r['split']=='train' and byid[r['region']]['use_for_training'] and byid[r['region']]['audit_status']!='quarantined'];assert not any(rows[i]['legend_part']=='18118' for i in trainids)
 with np.load(ROOT/'model/references.npz',allow_pickle=False) as z:
  n=int(z['original_reference_count']);prefix={k:z[k][:n].copy() for k in ['features','labels','parts','entry_ids']}
 with np.load(ROOT/'baseline_v4/model/texture_references.npz',allow_pickle=False) as z:bank={k:z[k].copy() for k in ['features','labels']}
 protocol=dict(seed=6113,weights_sha256=source_sha,label_lock_sha256=sha(ROOT/'new_data/label_lock.json'),manifest_sha256=sha(ROOT/'real_data/manifest.csv'),target_class=TARGET,steps=80,batch=256,validation_interval=5,arms=[dict(name='target_row',lr=.006,trainable='one 1280-dimensional row and bias'),dict(name='full_head',lr=.001,trainable='82-way linear head only')],encoder_frozen=True,origin_sampling={'new_real':.25,'old_real':.30,'prototype':.25,'old8':.20},loss='Per-source/geometry masked CE + .75 * temperature-2 KL on replay inputs; new real target inputs have no teacher penalty. Add the 230 original source symbols to supervised replay.',weight_decay=0,selection='Require all original nine validation regions correct AND no regression on any source symbol initially correct (training-related preservation constraint). Maximize joint VAL macro class accuracy, then new-class VAL correct count, then joint mean log true-class score. Includes original and expanded-bank epoch 0; ties earlier. No test/legacy predictions.',validation_ids=[s['id'] for s in oldval+newval],train_parent_group_count=len({rows[i]['parent_group'] for i in trainids}),new_train_parent_groups=lock['new_train_parent_groups'],new_train_native_regions=lock['split_counts']['train'],new_train_augmentation='Two additional label-preserving views per clean new native window: 0.75/0.9 scale on white canvas, contrast .95/1.05. No flips, no orientation change.',scoring=dict(head_weight=.5,reference_temperature=.04),control_warning='Old test images have already been inspected in earlier turns. Phase1 failed to improve that repeated check; phase2 adds another real source style and source-symbol preservation. Later checks remain development diagnostics, not a fresh benchmark. Original early encoder training provenance is incomplete.')
 dump(out/'protocol.json',protocol)
 # Augment only new TRAIN windows, retaining their true native parent identity.
 aug=[];new_native=[i for i in trainids if byid[rows[i]['region']].get('batch')=='clean_silty_v3'];assert len(new_native)==lock['split_counts']['train']
 for i in new_native:
  s=byid[rows[i]['region']];original=Image.open(ROOT/s['image']).convert('RGB');support=Image.open(ROOT/s['mask']);clean=Image.new('RGB',original.size,'white');clean.paste(original,mask=support);original=clean
  for j,scale in enumerate([.75,.9]):
   im=original.resize((round(original.width*scale),max(1,round(original.height*scale))),Image.Resampling.BILINEAR);im=ImageEnhance.Contrast(im).enhance([.95,1.05][j]);canvas=Image.new('RGB',(192,192),'white');canvas.paste(im,((192-im.width)//2,(192-im.height)//2));path=ROOT/'new_data/augmented'/f"{s['id']}_{j}.png";path.parent.mkdir(exist_ok=True);canvas.save(path);aug.append(dict(file=str(path.relative_to(ROOT)),region=s['id'],parent_group=s['parent_group'],class_id=s['class_id'],part=s['legend_part'],scale=scale,source_pixel_sha256=rows[i]['sha256']))
 ax=[]
 for first in range(0,len(aug),32):_,z=predict_with_features(api.model,[str(ROOT/r['file']) for r in aug[first:first+32]]);ax.append(z)
 ax=np.concatenate(ax);dump(ROOT/'new_data/training_augmentations.json',aug)
 symbol_entries=catalog['entries'];symbol_images=[normalize_patch(Image.open(ROOT/e['symbol']).convert('RGB')) for e in symbol_entries];symbol_features=[]
 for first in range(0,len(symbol_images),32):_,z=predict_with_features(api.model,symbol_images[first:first+32]);symbol_features.append(z)
 symbol_features=np.concatenate(symbol_features);symbol_x=torch.from_numpy(symbol_features)
 features=[];labels=[];groups=[];origins=[];parents=[]
 def add(z,y,g,origin,parent):features.append(z);labels.append(y);groups.append(g);origins.append(origin);parents.append(parent)
 for i in trainids:
  r=rows[i];s=byid[r['region']];origin='new_real' if s.get('batch')=='clean_silty_v3' else 'old_real';add(rx[i],names.index(r['class_id']),parts.index(r['legend_part'])*2,origin,r['parent_group'])
 for z,r in zip(ax,aug):add(z,names.index(r['class_id']),parts.index(r['part'])*2,'new_real',r['parent_group'])
 for i in range(n):
  e=entrymap[str(prefix['entry_ids'][i])];add(prefix['features'][i].astype(np.float32),int(prefix['labels'][i]),parts.index(e['legend_part'])*2+int(e['requires_geometry']),'prototype',e['parent_legend_id'])
 for z,e in zip(symbol_features,symbol_entries):add(z,names.index(e['class_id']),parts.index(e['legend_part'])*2+int(e['requires_geometry']),'prototype',e['parent_legend_id'])
 # The old real eight-class bank is replayed in eligible target-source legends.
 for pi,part in enumerate(parts):
  if not allowed[pi*2,target]:continue
  for j,(z,y) in enumerate(zip(bank['features'],bank['labels'])):
   if allowed[pi*2,int(y)]:add(z,int(y),pi*2,'old8',f'old8:{int(y)}:{j}')
 x=F.normalize(torch.from_numpy(np.stack(features)).float(),dim=1);y=torch.tensor(labels);mask=torch.from_numpy(allowed[np.array(groups)]);assert mask[torch.arange(len(x)),y].all()
 origin_classes={o:{labels[i] for i,v in enumerate(origins) if v==o} for o in protocol['origin_sampling']};parentset={};counts=Counter((o,c,p) for o,c,p in zip(origins,labels,parents))
 for o,c,p in counts:parentset.setdefault((o,c),set()).add(p)
 weights=torch.tensor([protocol['origin_sampling'][o]/len(origin_classes[o])/len(parentset[(o,c)])/counts[(o,c,p)] for o,c,p in zip(origins,labels,parents)],dtype=torch.float32)
 # Expanded native TRAIN bank. No augmentations, val, test or quarantine in support.
 expanded=copy.copy(api);real=rx[trainids].astype(np.float16).astype(np.float32);expanded.ref_x=np.concatenate([prefix['features'].astype(np.float32),real,bank['features']]);expanded.ref_y=np.r_[prefix['labels'],[names.index(rows[i]['class_id']) for i in trainids],bank['labels']];expanded.ref_parts=np.r_[prefix['parts'],np.full(len(trainids),-1),np.full(len(bank['labels']),-1)]
 valcases=[]
 for s in oldval+newval:
  ids=[i for i,r in enumerate(rows) if r['region']==s['id']];assert ids;z=rx[ids];_,es=api.entries(s['legend_part']);idx=sorted({names.index(e['class_id']) for e in es});similarity=expanded.reference_similarity(z,s['legend_part'],idx);rp=torch.softmax(torch.from_numpy(similarity)/.04,dim=1).numpy();valcases.append(dict(spec=s,z=torch.from_numpy(z),indices=idx,reference_scores=rp))
 symbol_cases=[]
 for i,e in enumerate(symbol_entries):
  _,es=api.entries(e['legend_part'],'linear_feature' if e['requires_geometry'] else 'layer');idx=sorted({names.index(x['class_id']) for x in es});both=[]
  for model in [api,expanded]:both.append(torch.softmax(torch.from_numpy(model.reference_similarity(symbol_features[i:i+1],e['legend_part'],idx))/.04,dim=1).numpy()[0])
  symbol_cases.append(dict(entry=e['entry_id'],target=names.index(e['class_id']),indices=idx,old_ref=both[0],new_ref=both[1]))
 head0=copy.deepcopy(api.model.model.model[-1].linear).float();protected_symbol_indices=[]
 def validation(head,use_original_bank=False):
  records=[]
  for c in valcases:
   s=c['spec'];idx=c['indices'];z=c['z']
   with torch.no_grad():h=F.softmax(head(z)[:,idx],dim=1).numpy()
   if use_original_bank:
    sim=api.reference_similarity(z.numpy(),s['legend_part'],idx);rp=torch.softmax(torch.from_numpy(sim)/.04,dim=1).numpy()
   else:rp=c['reference_scores']
   mean=(.5*h+.5*rp).mean(0);pred=names[idx[int(mean.argmax())]];score=float(mean[idx.index(names.index(s['class_id']))]);records.append(dict(region=s['id'],group='new_target' if s in newval else 'old_validation',target=s['class_id'],predicted=pred,correct=pred==s['class_id'],target_score=score))
  with torch.no_grad():symbol_logits=head(symbol_x).numpy()
  correct_symbols=[]
  for i,c in enumerate(symbol_cases):
   h=symbol_logits[i,c['indices']];h=np.exp(h-h.max());h/=h.sum();v=.5*h+.5*c['old_ref' if use_original_bank else 'new_ref'];correct_symbols.append(c['indices'][int(v.argmax())]==c['target'])
  regressions=[symbol_cases[i]['entry'] for i in protected_symbol_indices if not correct_symbols[i]]
  oldcorrect=sum(r['correct'] for r in records if r['group']=='old_validation');newcorrect=sum(r['correct'] for r in records if r['group']=='new_target');macro=float(np.mean([np.mean([r['correct'] for r in records if r['target']==cid]) for cid in {r['target'] for r in records}]));log=float(np.mean([np.log(max(r['target_score'],1e-9)) for r in records]));return dict(old_correct=oldcorrect,old_total=9,new_correct=newcorrect,new_total=2,macro_accuracy=macro,mean_log_true_class_score=log,records=records,known_symbols_correct=sum(correct_symbols),symbol_correct_flags=correct_symbols,known_symbol_regressions=regressions,selection_key=[macro,newcorrect,log],eligible=oldcorrect==9 and not regressions)
 original_validation=validation(head0,True);protected_symbol_indices=[i for i,c in enumerate(original_validation['symbol_correct_flags']) if c];base=validation(head0);best=dict(arm='previous',step=0,validation=original_validation);besthead=copy.deepcopy(head0)
 if base['eligible'] and tuple(base['selection_key'])>tuple(best['validation']['selection_key']):best=dict(arm='bank_only',step=0,validation=base)
 history=[];print('BASELINES','original',original_validation['old_correct'],original_validation['new_correct'],'bank_only',base['old_correct'],base['new_correct'],'protected_symbols',len(protected_symbol_indices),flush=True)
 with torch.no_grad():teacher=F.softmax(head0(x).masked_fill(~mask,-1e4)/2,dim=1)
 replay=torch.tensor([o!='new_real' for o in origins]);initialw=head0.weight.detach().clone();initialb=head0.bias.detach().clone()
 for arm in protocol['arms']:
  torch.manual_seed(6113);head=copy.deepcopy(head0);head.requires_grad_(True)
  if arm['name']=='target_row':
   wm=torch.zeros_like(head.weight);wm[target]=1;bm=torch.zeros_like(head.bias);bm[target]=1;head.weight.register_hook(lambda grad,m=wm:grad*m);head.bias.register_hook(lambda grad,m=bm:grad*m)
  optimizer=torch.optim.AdamW(head.parameters(),lr=arm['lr'],weight_decay=0);gen=torch.Generator().manual_seed(6113)
  for step in range(1,81):
   ids=torch.multinomial(weights,256,replacement=True,generator=gen);optimizer.zero_grad();logits=head(x[ids]).masked_fill(~mask[ids],-1e4);loss=F.cross_entropy(logits,y[ids]);keep=replay[ids]
   if keep.any():loss=loss+.75*4*F.kl_div(F.log_softmax(logits[keep]/2,dim=1),teacher[ids[keep]],reduction='batchmean')
   loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);optimizer.step()
   if step%5==0:
    v=validation(head);record=dict(arm=arm['name'],step=step,loss=float(loss),validation=v);history.append(record);print('STEP',arm['name'],step,'old',v['old_correct'],'new',v['new_correct'],'symbol_regressions',len(v['known_symbol_regressions']),'log',round(v['mean_log_true_class_score'],4),flush=True)
    if v['eligible'] and tuple(v['selection_key'])>tuple(best['validation']['selection_key']):best=copy.deepcopy(record);besthead=copy.deepcopy(head)
 net=copy.deepcopy(api.model.model).float();original_state={k:v.detach().clone() for k,v in net.state_dict().items()};net.model[-1].linear=besthead;checkpoint=out/'selected_head.pt';torch.save(dict(model=net.float().eval(),train_args={'task':'classify','imgsz':256}),checkpoint)
 changed=[k for k,v in original_state.items() if not torch.equal(v,net.state_dict()[k])];assert set(changed)<={'model.10.linear.weight','model.10.linear.bias'};changed_rows=[i for i in range(K) if not torch.equal(besthead.weight[i],initialw[i]) or not torch.equal(besthead.bias[i],initialb[i])]
 dump(out/'training.json',dict(protocol=protocol,original_validation=original_validation,bank_only_validation=base,best=best,history=history,head_changed=bool(changed),changed_rows=[names[i] for i in changed_rows],encoder_unchanged=True,expanded_native_train_windows=len(trainids),new_native_train_windows=len(new_native),new_augmentation_views=len(aug),elapsed_seconds=time.monotonic()-start))
 dump(out/'selection_lock.json',dict(arm=best['arm'],step=best['step'],checkpoint_sha256=sha(checkpoint),protocol_sha256=sha(out/'protocol.json'),training_sha256=sha(out/'training.json'),head_changed=bool(changed),changed_rows=[names[i] for i in changed_rows],selected_without_test_scores=True))
 assert sha(source)==source_sha;print('LOCKED',best['arm'],best['step'],'changed_rows',len(changed_rows),flush=True)
if __name__=='__main__':main()
