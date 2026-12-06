"""Fine-tune a source-conditioned YOLO11 classification head, replaying the v4 feature bank."""
import argparse,csv,json,sys,time
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline_v4'))
from model_layers import NormalizedLinear
from lithology.evidence import predict_with_features,sha256
from prepare_all import dump

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=1000);p.add_argument('--features-only',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(41);np.random.seed(41)
    catalog=json.loads((ROOT/'model/catalog.json').read_text());names=catalog['class_order'];parts=catalog['source_legend_parts']
    allowed=np.zeros((len(parts),len(names)),bool)
    allowed_modes=np.zeros((len(parts)*2,len(names)),bool)
    entry_by_id={e['entry_id']:e for e in catalog['entries']}
    for e in catalog['entries']:allowed[parts.index(e['legend_part']),names.index(e['class_id'])]=True
    for e in catalog['entries']:allowed_modes[parts.index(e['legend_part'])*2+int(e['requires_geometry']),names.index(e['class_id'])]=True
    rows=list(csv.DictReader((ROOT/'dataset/manifest.csv').open(encoding='utf-8-sig')))
    model=YOLO(ROOT/'baseline_v4/model/weights/lithology.pt')
    if list(model.names.values())!=names[:8]:raise ValueError('v4 output order changed')
    cache=ROOT/'training/features.npz';cache.parent.mkdir(exist_ok=True)
    if cache.exists():
        data=np.load(cache,allow_pickle=False);features=data['features'];assert list(data['files'])==[r['file'] for r in rows]
    else:
        blocks=[];start=time.time()
        for i in range(0,len(rows),64):
            images=[Image.open(ROOT/r['file']).convert('RGB') for r in rows[i:i+64]]
            _,f=predict_with_features(model,images);blocks.append(f)
            if i%512==0:print(f'features {i+len(images)}/{len(rows)} elapsed {time.time()-start:.1f}s',flush=True)
        features=np.concatenate(blocks);np.savez_compressed(cache,features=features,files=np.array([r['file'] for r in rows]))
    if args.features_only:return
    labels=np.array([names.index(r['class_id']) for r in rows]);groups=np.array([parts.index(r['legend_part']) for r in rows]);train=np.array([r['split']=='train' for r in rows]);val=np.array([r['split']=='synthetic_val' for r in rows]);test=np.array([r['split']=='synthetic_test' for r in rows])
    mode_groups=groups*2+np.array([int(entry_by_id[r['entry_id']]['requires_geometry']) for r in rows])
    bank=np.load(ROOT/'baseline_v4/model/texture_references.npz',allow_pickle=False)
    # Every applicable source legend must see the old examples during competition
    # with its own new classes. Restricting replay to part 2 leaves other heads unprotected.
    replay_blocks=[];replay_labels=[];replay_groups=[]
    for gi,part in enumerate(parts):
        keep=allowed_modes[gi*2,bank['labels']]
        replay_blocks.append(bank['features'][keep]);replay_labels.append(bank['labels'][keep]);replay_groups.append(np.full(int(keep.sum()),gi*2))
    replay=np.concatenate(replay_blocks);replay_y=np.concatenate(replay_labels);replay_g=np.concatenate(replay_groups)
    x=torch.from_numpy(np.concatenate([features[train],replay]));y=torch.from_numpy(np.r_[labels[train],replay_y]);g=torch.from_numpy(np.r_[mode_groups[train],replay_g])
    permitted=torch.from_numpy(allowed_modes)[g]
    if not permitted[torch.arange(len(y)),y].all():raise ValueError('Target excluded by legend mask')
    # Balance by semantic class. Replay remains influential without claiming new independent images.
    class_counts=np.bincount(y.numpy(),minlength=len(names));weights=torch.tensor(len(y)/(len(names)*class_counts),dtype=torch.float32)
    head=NormalizedLinear(1280,len(names))
    with torch.no_grad():
        head.weight.zero_();head.bias.zero_();head.weight[:8].copy_(model.model.model[-1].linear.weight);head.bias[:8].copy_(model.model.model[-1].linear.bias)
    old_logits=torch.from_numpy(replay)@head.weight[:8].detach().T+head.bias[:8].detach()
    optimizer=torch.optim.AdamW(head.parameters(),lr=.025,weight_decay=.001)
    history=[]
    for step in range(1,args.steps+1):
        head.train();optimizer.zero_grad();logits=head(x);masked=logits.masked_fill(~permitted,-1e4)
        loss=torch.nn.functional.cross_entropy(masked,y,weight=weights)
        # Preserve relative old-class logits, while new classes can compete on their own features.
        distill=torch.nn.functional.mse_loss(logits[-len(replay):,:8],old_logits)
        objective=loss+.025*distill;objective.backward();optimizer.step()
        if step==1 or step%100==0:
            head.eval()
            with torch.no_grad():
                a=head(torch.from_numpy(features[val]));a=a.masked_fill(~torch.from_numpy(allowed_modes[mode_groups[val]]),-1e4);acc=float((a.argmax(1).numpy()==labels[val]).mean())
            item=dict(step=step,loss=float(loss.detach()),distillation=float(distill.detach()),synthetic_val_accuracy=acc);history.append(item);print(item,flush=True)
    backbone={k:v.clone() for k,v in model.model.state_dict().items() if '.linear.' not in k}
    model.model.model[-1].linear=head;model.model.names=dict(enumerate(names));model.model.yaml['nc']=len(names);model.model.args['task']='classify'
    for k,v in backbone.items():assert torch.equal(v,model.model.state_dict()[k]),k
    torch.save(dict(model=deepcopy(model.model).float(),train_args={'task':'classify','imgsz':256},training_stage='v4 backbone; source-conditioned all-legend normalized linear head'),ROOT/'model/weights.pt')
    head.eval()
    with torch.no_grad():
        logits=head(torch.from_numpy(features)).numpy()
        masked=logits.copy();masked[~allowed_modes[mode_groups]]=-1e4;pred=masked.argmax(1)
    perclass={names[i]:dict(synthetic_test_total=int(((labels==i)&test).sum()),synthetic_test_correct=int(((labels==i)&test&(pred==labels)).sum())) for i in range(len(names))}
    # The reference bank excludes synthetic val/test. Diagnostics are distances, not calibrated probabilities.
    np.savez_compressed(ROOT/'model/references.npz',features=features[train].astype(np.float16),labels=labels[train],parts=groups[train],entry_ids=np.array([r['entry_id'] for r in rows])[train],names=np.array(names),legend_parts=np.array(parts))
    nearest=(features[test]@features[train].T).max(1)
    dump(ROOT/'training/report.json',dict(seed=41,steps=args.steps,classes=len(names),source_entries=len(catalog['entries']),backbone_frozen=True,base_weights_sha256=sha256(ROOT/'baseline_v4/model/weights/lithology.pt'),weights_sha256=sha256(ROOT/'model/weights.pt'),history=history,
        synthetic_test_accuracy=float((pred[test]==labels[test]).mean()),synthetic_test_count=int(test.sum()),per_class=perclass,
        warning='Synthetic validation and test reuse the same parent legend swatches. No independent real-section accuracy for the newly added classes is established.',
        replay_unique_examples=len(bank['labels']),replay_contexts=len(replay),class_training_counts=dict(zip(names,class_counts.tolist()))))
    np.savez_compressed(ROOT/'training/predictions.npz',logits=logits,labels=labels,parts=groups,predictions=pred,train=train,val=val,test=test)
    # Reload through Ultralytics and check that the serialized enlarged head produces the trained scores.
    reloaded=YOLO(ROOT/'model/weights.pt');sample_rows=rows[::max(1,len(rows)//32)];images=[Image.open(ROOT/r['file']).convert('RGB') for r in sample_rows]
    scores,ff=predict_with_features(reloaded,images)
    with torch.no_grad():expected=torch.softmax(head(torch.from_numpy(ff)),1).numpy()
    if not np.allclose(scores,expected,atol=.003,rtol=.02):raise ValueError('Checkpoint round-trip mismatch')
    print('SAVED',ROOT/'model/weights.pt',flush=True)
if __name__=='__main__':main()
