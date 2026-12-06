"""Freeze future paired mask checks without predicting or selecting weights."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 specs=json.loads((ROOT/'real_data/annotations.json').read_text());records=[]
 for s in specs:
  if s['audit_status']=='quarantined' or s['split']=='train' or s.get('batch')=='clean_silty_v3':continue
  original='audit/original_masks/'+Path(s['mask']).name
  records.append(dict(region_id=s['id'],split=s['split'],legend_part=s['legend_part'],source_page=s['source_page'],target_class=s['class_id'],target_entry=s['entry_id'],image=s['image'],mask=s['mask'],original_mask=original,bbox=s['bbox'],original_bbox=s['audit_original']['bbox'],sha256={f:sha(ROOT/f) for f in [s['image'],s['mask'],original]}))
 assert len(records)==21
 plan=dict(dataset_version=json.loads((ROOT/'model/dataset_binding.json').read_text())['version'],regions=records,binding_sha256=sha(ROOT/'model/dataset_binding.json'),annotations_sha256=sha(ROOT/'real_data/annotations.json'),method='Same retained regions, corrected labels, fixed model and updated TRAIN reference bank; compare original support mask/seed versus audited mask/seed.',not_an_unseen_benchmark=True,explanation='Audit images were inspected and quarantine changed the eligible set. Do not compare the revised six test cases directly to the historical ten-case result.',predictions_run=False)
 (ROOT/'field_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));print('Frozen',len(records),'future cases; no predictions run')
if __name__=='__main__':main()
