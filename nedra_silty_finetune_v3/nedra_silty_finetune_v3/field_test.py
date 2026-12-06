"""Future paired support-mask check. Not executed during dataset connection.

python field_test.py --split test --output results/masks_test.json
"""
import argparse,csv,hashlib,json
from pathlib import Path
import torch
from PIL import Image
from all_layers import AllLayersClassifier
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split',choices=['val','test','legacy_test','all'],default='test');p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output if a.output.is_absolute() else ROOT/a.output;table=out.with_suffix('.csv')
 if out.suffix.lower()!='.json':raise ValueError('Output must have a .json suffix')
 if out.exists() or table.exists():raise ValueError('Choose new output filenames')
 plan=json.loads((ROOT/'field_plan.json').read_text());assert sha(ROOT/'model/dataset_binding.json')==plan['binding_sha256'];binding=json.loads((ROOT/'model/dataset_binding.json').read_text())
 for file,h in binding['files_sha256'].items():assert sha(ROOT/file)==h,('Dataset or model changed; refresh version and field plan',file)
 assert sha(ROOT/'real_data/annotations.json')==plan['annotations_sha256'];torch.set_num_threads(4);api=AllLayersClassifier();records=[]
 for s in plan['regions']:
  if a.split!='all' and s['split']!=a.split:continue
  for file,h in s['sha256'].items():assert sha(ROOT/file)==h,file
  image=Image.open(ROOT/s['image']).convert('RGB');before=api.predict_on_sheet(image,s['original_bbox'],Image.open(ROOT/s['original_mask']),s['legend_part']);after=api.predict_on_sheet(image,s['bbox'],Image.open(ROOT/s['mask']),s['legend_part'])
  def correct(r):return (r.get('candidate') or {}).get('class_id')==s['target_class']
  records.append(dict(region_id=s['region_id'],split=s['split'],target_class=s['target_class'],target_entry=s['target_entry'],original_mask=before,updated_mask=after,original_correct=correct(before),updated_correct=correct(after)))
 summary={split:dict(regions=sum(r['split']==split for r in records),original_correct=sum(r['original_correct'] for r in records if r['split']==split),updated_correct=sum(r['updated_correct'] for r in records if r['split']==split)) for split in sorted({r['split'] for r in records})};out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(summary=summary,records=records,method=plan['method'],not_an_unseen_benchmark=True,field_plan_sha256=sha(ROOT/'field_plan.json'),weights_sha256=api.report['weights_sha256'],reference_bank_sha256=sha(ROOT/'model/references.npz'),all_results_require_review=True),ensure_ascii=False,indent=2))
 with table.open('w',encoding='utf-8-sig',newline='') as f:
  fields=['region_id','split','target_class','original_candidate','updated_candidate','original_correct','updated_correct'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in records:w.writerow({k:(r['original_mask'].get('candidate') or {}).get('class_id') if k=='original_candidate' else (r['updated_mask'].get('candidate') or {}).get('class_id') if k=='updated_candidate' else r[k] for k in fields})
 print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
