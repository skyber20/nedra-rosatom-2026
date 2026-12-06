"""Source-conditioned lithology from v4 YOLO features. Geometry supplies layer masks."""
import argparse,csv,json,re,sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline_v4'))
from lithology.evidence import predict_with_features,sha256
from lithology.selective import extract_patches,nonoverlapping_count
from stable_windows import image_windows
from mask_support import seeded_component
from predict_layer import MaskLayerClassifier


def resolve_legend(value,parts):
    value=str(value).strip().lower()
    if value in parts:return value
    m=re.fullmatch(r'(?:folder|папка)\s*([123])(?:\.pdf)?',value)
    if m and m[1] in parts:return m[1]
    m=re.fullmatch(r'(?:part|p)([123])(?:\.pdf)?',value)
    if m and m[1] in parts:return m[1]
    m=re.fullmatch(r'(17363|17435|17905|18108|18118)(?:\.pdf)?',value)
    if m:return m[1]
    raise ValueError('Unknown legend. Choose explicitly from: '+', '.join(parts))

class AllLayersClassifier:
    def __init__(self,root=ROOT,verify=True,reference_assist=True):
        self.root=Path(root);self.catalog=json.loads((self.root/'model/catalog.json').read_text(encoding='utf-8'))
        self.report=json.loads((self.root/'training/report.json').read_text(encoding='utf-8'))
        self.names=self.catalog['class_order'];self.classes=self.catalog['classes'];self.parts=self.catalog['source_legend_parts']
        self.weights=self.root/'model/weights.pt'
        if verify and sha256(self.weights)!=self.report['weights_sha256']:raise ValueError('Expanded weights checksum mismatch')
        self.model=YOLO(self.weights)
        if list(self.model.names.values())!=self.names:raise ValueError('Catalog/checkpoint class mismatch')
        self.weight=self.model.model.model[-1].linear.weight.detach().cpu().numpy().copy()
        self.bias=self.model.model.model[-1].linear.bias.detach().cpu().numpy().copy()
        self.baseline=None
        with np.load(self.root/'model/references.npz',allow_pickle=False) as data:
            self.ref_x=data['features'].astype(np.float32);self.ref_y=data['labels'].copy();self.ref_parts=data['parts'].copy()
        # v4's training bank supplies real old-class textures; no new validation regions enter it.
        with np.load(self.root/'baseline_v4/model/texture_references.npz',allow_pickle=False) as old:
            if list(old['names'])!=self.names[:8]:raise ValueError('v4 reference order differs')
            self.ref_x=np.concatenate([self.ref_x,old['features']]);self.ref_y=np.r_[self.ref_y,old['labels']]
            self.ref_parts=np.r_[self.ref_parts,np.full(len(old['labels']),-1)]
        self.scoring=dict(head_weight=1.,reference_temperature=.03)
        config=self.root/'model/scoring.json'
        if reference_assist and config.exists():
            self.scoring=json.loads(config.read_text(encoding='utf-8'))
            if self.scoring['weights_sha256']!=self.report['weights_sha256']:raise ValueError('Scoring policy/checkpoint mismatch')
    def entries(self,legend_part,geometry='layer'):
        part=resolve_legend(legend_part,self.parts)
        if geometry not in ('layer','linear_feature','all'):raise ValueError('geometry must be layer, linear_feature or all')
        entries=[e for e in self.catalog['entries'] if e['legend_part']==part and (geometry=='all' or e['requires_geometry']==(geometry=='linear_feature'))]
        if not entries:raise ValueError(f'No {geometry} entries in legend {part}')
        return part,entries
    def predict_features(self,features,legend_part,geometry='layer'):
        part,entries=self.entries(legend_part,geometry);indices=sorted({self.names.index(e['class_id']) for e in entries})
        logits=features@self.weight[indices].T+self.bias[indices]
        logits-=logits.max(1,keepdims=True);scores=np.exp(logits);scores/=scores.sum(1,keepdims=True)
        if self.scoring['head_weight']<1:
            similarity=self.reference_similarity(features,part,indices)
            reference_logits=similarity/self.scoring['reference_temperature']
            reference_logits-=reference_logits.max(1,keepdims=True)
            reference_scores=np.exp(reference_logits);reference_scores/=reference_scores.sum(1,keepdims=True)
            a=self.scoring['head_weight'];scores=a*scores+(1-a)*reference_scores
        return scores,indices,entries,part
    def reference_similarity(self,features,part,indices):
        group=self.parts.index(part);columns=[]
        for i in indices:
            use=((self.ref_parts==group)|(self.ref_parts==-1))&(self.ref_y==i)
            columns.append((features@self.ref_x[use].T).max(1) if use.any() else np.full(len(features),-1.))
        return np.stack(columns,axis=1)
    def _predict(self,patches,boxes,legend_part,geometry='layer'):
        part,entries=self.entries(legend_part,geometry)
        base=dict(model_version=self.catalog.get('version','v4_all_layers'),legend_part=part,geometry=geometry,scoring_head_weight=self.scoring['head_weight'],weights_sha256=self.report['weights_sha256'],window_count=len(patches),patch_boxes_global=[list(b) for b in boxes])
        if not patches:return dict(**base,status='unknown',candidate=None,prediction=None,label=None,top3=[],review_required=True,review_reasons=['insufficient_texture_or_mask_coverage'],diagnostics={})
        _,features=predict_with_features(self.model,patches);scores,indices,entries,part=self.predict_features(features,part,geometry)
        mean=scores.mean(0);order=np.argsort(mean)[::-1];best=int(order[0]);class_index=indices[best];class_id=self.names[class_index]
        def row(j):
            cid=self.names[indices[int(j)]];es=[e for e in entries if e['class_id']==cid]
            return dict(class_id=cid,name=es[0]['description'],legend_id=es[0]['parent_legend_id'],entry_id=es[0]['entry_id'],score=float(mean[j]),training_support=self.classes[cid]['origin'])
        candidate=row(best);agreement=float((scores.argmax(1)==best).mean());margin=float(mean[best]-mean[order[1]]) if len(order)>1 else float(mean[best])
        refmask=((self.ref_parts==self.parts.index(part))|(self.ref_parts==-1))&(self.ref_y==class_index)
        distances=1-(features@self.ref_x[refmask].T).max(1) if refmask.any() else np.ones(len(features))
        reasons=['expanded_head_requires_field_validation']
        if self.classes[class_id]['origin']=='legend_only':reasons.append('legend_only_class')
        if candidate['score']<.65:reasons.append('low_score')
        if margin<.15:reasons.append('small_class_margin')
        if agreement<.6:reasons.append('windows_disagree')
        if nonoverlapping_count(boxes)<2:reasons.append('insufficient_spatial_evidence')
        if float(np.median(distances))>.2:reasons.append('weak_legend_texture_match')
        if any(e['requires_geometry'] for e in entries if e['class_id']==class_id):reasons.append('linear_symbol_requires_geometry')
        return dict(**base,status='candidate',candidate=candidate,label=candidate['name'],prediction=None,top3=[row(j) for j in order[:3]],review_required=True,review_reasons=reasons,
                    diagnostics=dict(window_agreement=agreement,margin=margin,nonoverlapping_patches=nonoverlapping_count(boxes),median_reference_cosine_distance=float(np.median(distances)),score_note='Conditional head/reference score, not a calibrated probability'))
    def predict_crop(self,image,legend_part,mask=None,geometry='layer'):
        if mask is not None and mask.size!=image.size:raise ValueError('Mask and crop dimensions differ')
        # A supplied crop is already a single layer; artifact holes must use the
        # same fixed native frames as preparation and the sheet-mask interface.
        support=mask if mask is not None else Image.new('L',image.size,255)
        windows=image_windows(image,support,dict(split='inference'))
        return self._predict([im for im,box in windows],[box for im,box in windows],legend_part,geometry)
    def predict_on_sheet(self,sheet,bbox,layer_mask,legend_part,geometry='layer',mode='extended'):
        if mode not in ('extended','baseline'):raise ValueError('mode must be extended or baseline')
        if layer_mask.size!=sheet.size:raise ValueError('Mask and sheet dimensions differ')
        if len(bbox)!=4 or any(not isinstance(v,(int,np.integer)) for v in bbox):raise ValueError('bbox needs four integer pixel coordinates')
        l,t,r,b=bbox
        if not(0<=l<r<=sheet.width and 0<=t<b<=sheet.height):raise ValueError('bbox lies outside the sheet')
        part,_=self.entries(legend_part,geometry)
        if mode=='baseline':
            if self.baseline is None:self.baseline=MaskLayerClassifier(self.root/'baseline_v4/model')
            result=self.baseline.predict_on_sheet(sheet,bbox,layer_mask)
            result['model_version']='v4_original';result['legend_part']=part
            return result
        component_mask=seeded_component(layer_mask,bbox)
        if not np.asarray(component_mask).any():return self._predict([],[],part,geometry)
        windows=image_windows(sheet,component_mask,dict(split='inference'))
        result=self._predict([im for im,_ in windows],[box for _,box in windows],part,geometry)
        result['context']=dict(mode='multiple_contexts_in_seeded_component',seed_bbox=list(bbox),coordinate_frame='supplied sheet pixels')
        return result

def export(rows,path):
    fields=['region','legend_part','class_id','rock_name','legend_id','entry_id','score','review_required','review_reasons']
    records=[]
    for row in rows:
        r=row['result'];c=r.get('candidate') or {};records.append(dict(region=row['region'],legend_part=r.get('legend_part'),class_id=c.get('class_id'),rock_name=c.get('name'),legend_id=c.get('legend_id'),entry_id=c.get('entry_id'),score=c.get('score'),review_required=r['review_required'],review_reasons=', '.join(r['review_reasons'])))
    if path.suffix.lower()=='.xlsx':
        from openpyxl import Workbook
        wb=Workbook();ws=wb.active;ws.title='Породы';ws.append(fields)
        for r in records:ws.append([r[k] for k in fields])
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(75,max(15,max(len(str(c.value or '')) for c in col)+2))
        wb.save(path)
    else:
        with path.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path);p.add_argument('output',type=Path);p.add_argument('--legend',required=True);p.add_argument('--regions',type=Path);p.add_argument('--mask',type=Path);p.add_argument('--mode',choices=['extended','baseline'],default='extended');p.add_argument('--geometry',choices=['layer','linear_feature','all'],default='layer');p.add_argument('--table',type=Path);p.add_argument('--overlay',type=Path)
    p.add_argument('--head-only',action='store_true',help='Disable optional texture reference assistance')
    args=p.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(3)
    for out in [args.output,args.table,args.overlay]:
        if out and out.exists():raise ValueError(f'Output exists: {out}')
        if out:out.parent.mkdir(parents=True,exist_ok=True)
    if args.regions and args.mask:p.error('Use --regions OR --mask')
    if args.mode=='baseline' and not args.regions:p.error('Baseline mode requires --regions with full sheet masks and seed bbox')
    model=AllLayersClassifier(reference_assist=not args.head_only);sheet=Image.open(args.image).convert('RGB');rows=[];specs=[]
    if args.regions:
        specs=json.loads(args.regions.read_text(encoding='utf-8-sig'))
        for i,s in enumerate(specs):
            mask=Image.open(args.regions.parent/s['layer_mask']).convert('L')
            r=model.predict_on_sheet(sheet,s['bbox'],mask,args.legend,geometry=s.get('geometry',args.geometry),mode=args.mode)
            rows.append(dict(region=s.get('region',str(i)),result=r))
    else:
        mask=Image.open(args.mask).convert('L') if args.mask else None
        rows=[dict(region='crop',result=model.predict_crop(sheet,args.legend,mask=mask,geometry=args.geometry))]
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(dict(regions=rows),ensure_ascii=False,indent=2),encoding='utf-8')
    if args.table:export(rows,args.table)
    if args.overlay:
        overlay=sheet.copy();d=ImageDraw.Draw(overlay)
        try:font=ImageFont.truetype('DejaVuSans.ttf',max(12,min(30,sheet.width//50)))
        except OSError:font=ImageFont.load_default()
        for i,row in enumerate(rows):
            c=row['result'].get('candidate') or {};box=specs[i]['bbox'] if specs else [0,0,sheet.width,sheet.height]
            d.rectangle(box,outline='red',width=2);label=f"{row['region']}: {c.get('name','unknown')} [?]"
            bounds=d.textbbox((0,0),label,font=font);tw=bounds[2]-bounds[0];th=bounds[3]-bounds[1]
            tx=max(0,min(box[0],sheet.width-tw-8));ty=max(0,box[1]-th-10)
            d.rectangle((tx,ty,tx+tw+6,ty+th+8),fill='white',outline='red')
            d.text((tx+3,ty-bounds[1]+3),label,fill='red',font=font)
        overlay.save(args.overlay)
    print(json.dumps([{ 'region':r['region'],'candidate':r['result'].get('candidate'),'review_required':r['result']['review_required']} for r in rows],ensure_ascii=False))
if __name__=='__main__':main()
