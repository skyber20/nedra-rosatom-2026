"""Post-selection exploratory ablation on a previously inspected error.

This diagnostic NEVER selects configuration or changes training data/masks.
It compares removal of caption/contact connected components on fixed frames.
"""
import hashlib,json
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from all_layers import AllLayersClassifier
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(4);rid='D049_18118_p018';s=next(s for s in json.loads((ROOT/'real_data/annotations.json').read_text()) if s['id']==rid);original=np.asarray(Image.open(ROOT/'audit/original_masks'/Path(s['mask']).name))>=128;updated=np.asarray(Image.open(ROOT/s['mask']))>=128;removed=original&~updated;_,labels,stats,_=cv2.connectedComponentsWithStats(removed.astype('uint8'),8);groups=[]
 for lab,(x,y,w,h,area) in enumerate(stats[1:],1):groups.append(dict(label=lab,bbox=[int(x),int(y),int(x+w),int(y+h)],area=int(area),kind='lower_contact_exclusion' if w>.8*original.shape[1] else 'caption_exclusion'))
 cases=[('original_support',original)]
 for g in groups:cases.append(('only_'+g['kind'],original&(labels!=g['label'])))
 cases.append(('audited_support',updated));im=Image.open(ROOT/s['image']).convert('RGB');api=AllLayersClassifier();records=[]
 for name,m in cases:
  result=api.predict_on_sheet(im,s['bbox'],Image.fromarray((m*255).astype('uint8')),s['legend_part']);records.append(dict(case=name,predicted=result['candidate']['class_id'],name=result['candidate']['name'],correct=result['candidate']['class_id']==s['class_id'],score=result['candidate']['score'],window_count=result['window_count'],boxes=result['patch_boxes_global'],top3=result['top3']))
 assert all(r['boxes']==records[0]['boxes'] for r in records),'Frames must be identical for this ablation'
 out=dict(region=rid,target=s['name'],target_class=s['class_id'],weights_sha256=sha(ROOT/'model/weights.pt'),bank_sha256=sha(ROOT/'model/references.npz'),implementation_sha256=sha(ROOT/'stable_windows.py'),excluded_components=groups,records=records,post_selection_exploratory_only=True,not_used_for_parameter_selection=True,masks_on_disk_unchanged=True)
 (ROOT/'results/mask_content_ablation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print([(r['case'],r['name'],r['correct'],r['window_count']) for r in records])
if __name__=='__main__':main()
