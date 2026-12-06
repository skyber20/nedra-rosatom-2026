"""Adapt the 82-class head to reviewed real interiors; keep all test regions sealed until evaluation."""
import csv,json,sys,shutil
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline_v4'))
from model_layers import NormalizedLinear
from lithology.evidence import sha256
from all_layers import AllLayersClassifier
from prepare_all import dump

def softmax(a):
    a=a-a.max(1,keepdims=True);e=np.exp(a);return e/e.sum(1,keepdims=True)

def main():
    torch.set_num_threads(4);torch.manual_seed(67)
    source=ROOT/'model/previous_all_weights.pt'
    if not source.exists():
        shutil.copy2(ROOT/'model/weights.pt',source)
        shutil.copy2(ROOT/'model/catalog.json',ROOT/'training/previous_catalog.json')
        shutil.copy2(ROOT/'training/report.json',ROOT/'training/previous_report.json')
    catalog=json.loads((ROOT/'training/previous_catalog.json').read_text());names=catalog['class_order'];parts=catalog['source_legend_parts'];entries={e['entry_id']:e for e in catalog['entries']}
    checkpoint=YOLO(source);head=deepcopy(checkpoint.model.model[-1].linear).float();head.requires_grad_(True);initial_w=head.weight.detach().numpy().copy();initial_b=head.bias.detach().numpy().copy()
    np.savez_compressed(ROOT/'training/previous_head.npz',weight=initial_w,bias=initial_b)
    rows=list(csv.DictReader((ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig')));real=np.load(ROOT/'real_data/features.npz',allow_pickle=False);assert list(real['files'])==[r['file'] for r in rows];rx=real['features']
    specs=json.loads((ROOT/'real_data/annotations.json').read_text());specs=[s for s in specs if s.get('audit_status')!='quarantined'];train=np.array([r['split']=='train' for r in rows]);val=np.array([r['split']=='val' for r in rows]);ry=np.array([names.index(r['class_id']) for r in rows]);rg=np.array([parts.index(r['legend_part'])*2 for r in rows])
    assert not any(r['legend_part']=='18118' for r in rows if r['split']=='train')
    allowed=np.zeros((len(parts)*2,len(names)),bool)
    for e in catalog['entries']:allowed[parts.index(e['legend_part'])*2+int(e['requires_geometry']),names.index(e['class_id'])]=True
    synthetic=list(csv.DictReader((ROOT/'dataset/manifest.csv').open(encoding='utf-8-sig')));cache=np.load(ROOT/'training/features.npz',allow_pickle=False);assert list(cache['files'])==[r['file'] for r in synthetic];sx=cache['features'];st=np.array([r['split']=='train' for r in synthetic]);sg=np.array([parts.index(r['legend_part'])*2+int(entries[r['entry_id']]['requires_geometry']) for r in synthetic]);original_reference_count=int(st.sum())
    bank=np.load(ROOT/'baseline_v4/model/texture_references.npz',allow_pickle=False);memory=[sx[st]];groups=[sg[st]]
    for gi,part in enumerate(parts):
        keep=allowed[gi*2,bank['labels']];memory.append(bank['features'][keep]);groups.append(np.full(int(keep.sum()),gi*2))
    mx=torch.from_numpy(np.concatenate(memory));mg=np.concatenate(groups);mmask=torch.from_numpy(allowed[mg]);xt=torch.from_numpy(rx[train]);yt=torch.from_numpy(ry[train]);rmask=torch.from_numpy(allowed[rg[train]])
    # Region/class balance prevents one long, heavily tiled interior dominating the fit.
    train_rows=[r for r in rows if r['split']=='train'];counts={rid:sum(r['region']==rid for r in train_rows) for rid in {r['region'] for r in train_rows}};parent_counts={cid:len({r['parent_group'] for r in train_rows if r['class_id']==cid}) for cid in {r['class_id'] for r in train_rows}}
    parent_windows={pid:sum(r['parent_group']==pid for r in train_rows) for pid in {r['parent_group'] for r in train_rows}}
    sw=torch.tensor([1/(parent_windows[r['parent_group']]*parent_counts[r['class_id']]) for r in train_rows],dtype=torch.float32);sw/=sw.sum()
    with torch.no_grad():teacher=head(mx).detach();teacher_probs=torch.softmax(teacher.masked_fill(~mmask,-1e4)/2,1)
    api=AllLayersClassifier(reference_assist=False)
    # Reference support uses only TRAIN real regions. The existing synthetic prefix is retained verbatim.
    base=np.load(ROOT/'model/references.npz',allow_pickle=False);refx=base['features'][:original_reference_count].copy();refy=base['labels'][:original_reference_count].copy();refg=base['parts'][:original_reference_count].copy();refids=base['entry_ids'][:original_reference_count].copy()
    real_ref=rx[train].astype(np.float16);api.ref_x=np.concatenate([refx.astype(np.float32),real_ref.astype(np.float32),bank['features']]);api.ref_y=np.r_[refy,ry[train],bank['labels']];api.ref_parts=np.r_[refg,np.full(int(train.sum()),-1),np.full(len(bank['labels']),-1)]
    val_cases=[]
    for s in specs:
        if s['split']!='val':continue
        use=np.array([r['region']==s['id'] for r in rows]);_,es=api.entries(s['legend_part']);idx=sorted({names.index(e['class_id']) for e in es});nn=softmax(api.reference_similarity(rx[use],s['legend_part'],idx)/.04)
        val_cases.append(dict(spec=s,x=rx[use],indices=np.array(idx),nn=nn))
    def validation(w,b):
        records=[]
        for o in val_cases:
            h=softmax(o['x']@w[o['indices']].T+b[o['indices']]);scores=.5*h+.5*o['nn'];mean=scores.mean(0);pred=names[int(o['indices'][mean.argmax()])];target=o['spec']['class_id'];tp=float(mean[list(o['indices']).index(names.index(target))]);records.append(dict(region=o['spec']['id'],target=target,prediction=pred,correct=pred==target,target_score=tp))
        macro=float(np.mean([np.mean([r['correct'] for r in records if r['target']==cid]) for cid in {r['target'] for r in records}]))
        return dict(correct=sum(r['correct'] for r in records),total=len(records),macro_accuracy=macro,mean_log_target_score=float(np.mean([np.log(max(r['target_score'],1e-9)) for r in records])),records=records)
    history=[];best=None;optimizer=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.001)
    for step in range(401):
        if step%50==0:
            v=validation(head.weight.detach().numpy(),head.bias.detach().numpy());record=dict(step=step,validation=v);history.append(record);key=(v['macro_accuracy'],v['correct'],v['mean_log_target_score'],-step)
            if best is None or key>best['key']:best=dict(key=key,step=step,state=deepcopy(head.state_dict()),validation=v)
            print('step',step,'validation',v['correct'],'/',v['total'],'log score',v['mean_log_target_score'],flush=True)
        if step==400:break
        optimizer.zero_grad();rlog=head(xt).masked_fill(~rmask,-1e4);real_loss=(torch.nn.functional.cross_entropy(rlog,yt,reduction='none')*sw).sum();mlog=head(mx);kl=torch.nn.functional.kl_div(torch.log_softmax(mlog.masked_fill(~mmask,-1e4)/2,1),teacher_probs,reduction='batchmean')*4;mse=torch.nn.functional.mse_loss(mlog,teacher);loss=real_loss+3*kl+.05*mse;loss.backward();optimizer.step()
    head.load_state_dict(best['state']);checkpoint.model.model[-1].linear=head;checkpoint.model.names=dict(enumerate(names));checkpoint.model.yaml['nc']=len(names)
    # The visual encoder must not change: old and new reference vectors remain compatible.
    original=YOLO(source)
    for k,v in original.model.state_dict().items():
        if '.linear.' not in k:assert torch.equal(v,checkpoint.model.state_dict()[k]),k
    stage='unchanged real_regions_01 head; expanded train reference bank; fine-tuning rejected by validation' if best['step']==0 else '82-class head adapted to diverse real regions; encoder frozen'
    torch.save(dict(model=deepcopy(checkpoint.model).float(),train_args={'task':'classify','imgsz':256},training_stage=stage),ROOT/'model/weights.pt')
    newids=np.array([r['entry_id'] for r in train_rows]);np.savez_compressed(ROOT/'model/references.npz',features=np.concatenate([refx,real_ref]),labels=np.r_[refy,ry[train]],parts=np.r_[refg,np.full(int(train.sum()),-1)],entry_ids=np.r_[refids,newids],names=np.array(names),legend_parts=np.array(parts),original_reference_count=original_reference_count,real_source_parts=np.array([r['legend_part'] for r in train_rows]),real_region_ids=np.array([r['region'] for r in train_rows]))
    for cid in {r['class_id'] for r in train_rows}:
        relevant=[s for s in specs if s['split']=='train' and s['class_id']==cid];catalog['classes'][cid]['origin']='real_regions';catalog['classes'][cid]['real_train_regions']=len(relevant);catalog['classes'][cid]['real_train_pdfs']=sorted({s['legend_part'] for s in relevant})
    catalog['version']='v4_all_layers_real_diverse_02';dump(ROOT/'model/catalog.json',catalog)
    digest=sha256(ROOT/'model/weights.pt');dump(ROOT/'model/scoring.json',dict(head_weight=.5,reference_temperature=.04,weights_sha256=digest,selection='Mixing retained from prior synthetic calibration; head checkpoint selected on real validation only. Test PDF18118 real windows unused.'))
    report=dict(seed=67,steps=400,selected_step=best['step'],classes=len(names),backbone_frozen=True,base_weights_sha256=sha256(ROOT/'baseline_v4/model/weights/lithology.pt'),weights_sha256=digest,previous_weights_sha256=sha256(source),real_train_windows=int(train.sum()),real_train_regions=sum(s['split']=='train' for s in specs),real_train_parent_groups=len(parent_windows),real_train_classes=len(set(ry[train])),validation=best['validation'],history=history,original_reference_count=original_reference_count,reserved_real_test_pdf='18118',fresh_test_pages=[18,23,28,32],real_train_region_ids=sorted(counts),warnings=['No fresh or legacy real test regions used in training, reference support, or checkpoint selection.','All supplied legend references, including PDF18118, remain allowed.','Historical v4 backbone/old-bank training sources are incompletely known.','Real labels are provisional assistant visual matches.','Some validation pages share source PDFs with different training pages.'])
    report['selected_strategy']='reference_bank_expansion_with_unchanged_head' if best['step']==0 else 'fine_tuned_head_with_expanded_references'
    report['head_parameters_changed']=best['step']!=0
    dump(ROOT/'training/real_finetune_report.json',report);dump(ROOT/'training/report.json',report)
    print('SAVED step',best['step'],digest,flush=True)
if __name__=='__main__':main()
