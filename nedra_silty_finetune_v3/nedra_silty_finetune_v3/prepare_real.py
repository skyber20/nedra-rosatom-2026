"""Extract identical native mask-aware windows for real training and inference."""
import csv,json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline_v4'))
from stable_windows import image_windows
from mask_support import seeded_component
from ultralytics import YOLO
from lithology.evidence import predict_with_features
from prepare_all import dump

def main():
    torch.set_num_threads(4);inventory=json.loads((ROOT/'real_data/annotations.json').read_text());specs=[s for s in inventory if s.get('audit_status')!='quarantined'];model=YOLO(ROOT/'model/weights.pt');rows=[];features=[]
    if any(s['split']=='train' and not s.get('use_for_training',False) for s in specs):raise ValueError('Active train region lacks explicit training permission')
    bypage={}
    for s in specs:
        key=(s['legend_part'],s['source_page'])
        if key in bypage and bypage[key]!=s['split']:raise ValueError('New real page leaks across splits')
        bypage[key]=s['split']
    assert not any(s['legend_part']=='18118' and s['split'] not in ('test','legacy_test') for s in specs)
    for s in specs:
        sheet=Image.open(ROOT/s['image']).convert('RGB');mask=Image.open(ROOT/s['mask']).convert('L');assert sheet.size==mask.size
        windows=image_windows(sheet,seeded_component(mask,s['bbox']),dict(split='inference'))
        if not windows:raise ValueError(f'No usable native windows: {s["id"]}')
        patches=[im for im,_ in windows];_,x=predict_with_features(model,patches);features.append(x)
        for i,(im,box) in enumerate(windows):
            out=ROOT/'real_data/windows'/s['split']/s['id']/f'{i:03}.png';out.parent.mkdir(parents=True,exist_ok=True);im.save(out)
            globalbox=[box[0]+s['source_bbox'][0],box[1]+s['source_bbox'][1],box[2]+s['source_bbox'][0],box[3]+s['source_bbox'][1]]
            rows.append(dict(file=str(out.relative_to(ROOT)),region=s['id'],parent_group=s['parent_group'],class_id=s['class_id'],entry_id=s['entry_id'],legend_part=s['legend_part'],source_page=s['source_page'],split=s['split'],bbox=json.dumps(box),source_bbox=json.dumps(globalbox),sha256=hashlib.sha256(im.tobytes()).hexdigest()))
        print(s['id'],s['split'],len(windows),flush=True)
    with (ROOT/'real_data/manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keep={r['file'] for r in rows}
    for old in (ROOT/'real_data/windows').rglob('*.png'):
        if old.relative_to(ROOT).as_posix() not in keep:old.unlink()
    np.savez_compressed(ROOT/'real_data/features.npz',features=np.concatenate(features),files=np.array([r['file'] for r in rows]))
    import importlib.metadata
    tracked=['model/weights.pt','real_data/annotations.json','real_data/manifest.csv','real_data/features.npz','mask_support.py','stable_windows.py','window_config.json','baseline_v4/windows.py','baseline_v4/lithology/evidence.py']
    dump(ROOT/'real_data/features_meta.json',dict(files_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in tracked},windows=len(rows),feature_dimensions=int(np.concatenate(features).shape[1]),mask_component_selection='same seeded_component in preparation and inference',environment={p:importlib.metadata.version(p) for p in ['torch','torchvision','ultralytics','numpy','Pillow']}))
    names={s['class_id']:s['name'] for s in specs};classes=[]
    for cid in sorted(names):
        group=[s for s in specs if s['class_id']==cid];windows=[r for r in rows if r['class_id']==cid]
        classes.append(dict(class_id=cid,name=names[cid],regions_by_split={k:sum(s['split']==k for s in group) for k in ('train','val','test','legacy_test')},pages=sorted({f'{s["legend_part"]}:{s["source_page"]}' for s in group}),windows_by_split={k:sum(s['split']==k for s in windows) for k in ('train','val','test','legacy_test')}))
    dump(ROOT/'real_data/summary.json',dict(inventory_regions=len(inventory),quarantined_regions=len(inventory)-len(specs),regions=len(specs),new_classes_with_real_training=sum(c['regions_by_split']['train']>0 for c in classes),regions_by_split=dict(Counter(s['split'] for s in specs)),windows_by_split=dict(Counter(s['split'] for s in rows)),classes=classes,
      reserved_real_test_pdf='18118',validation_page_split_note='Whole pages assigned by split_plan.json; original val pages also retained. Validation PDFs can share different pages with training. New test uses only pages 18118:18,23,28,32. Prior test is legacy_test.',frequency_note='Selected diverse interiors, not an exhaustive frequency ranking. Region/page counts are observations; window counts are correlated.',
      provenance_warning='Assistant visual legend matching; provisional, no expert geologist approval. Only interiors annotated. v4 backbone and old-bank provenance is incomplete. All supplied legend references remain available, including the reserved document legend.'))
    print((ROOT/'real_data/summary.json').read_text(),flush=True)
if __name__=='__main__':main()
