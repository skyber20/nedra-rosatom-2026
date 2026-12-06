"""Small manually selected real-section smoke check, not a population accuracy estimate."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from all_layers import AllLayersClassifier,ROOT,export
from prepare_all import dump
WORKSPACE=ROOT.parent

def prepare():
    out=ROOT/'examples/new_types';out.mkdir(parents=True,exist_ok=True)
    src=WORKSPACE/'nedra_yolo_expanded/pages/17905_p009.png';sheet=Image.open(src).convert('RGB');box=[1700,1170,3900,1450];crop=sheet.crop(box);crop.save(out/'17905_detail.png')
    specs=[]
    cases=[('sand_grus','F17905_10',[3200,1210,3800,1250]),('clayey_sand','F17905_09',[1800,1325,2100,1370]),('rubble','F17905_14',[2500,1365,2900,1405])]
    for rid,eid,b in cases:
        local=[b[0]-box[0],b[1]-box[1],b[2]-box[0],b[3]-box[1]];mask=Image.new('L',crop.size);ImageDraw.Draw(mask).rectangle((local[0],local[1],local[2]-1,local[3]-1),fill=255);mask.save(out/f'{rid}_mask.png')
        specs.append(dict(region=rid,target_entry=eid,layer_mask=f'{rid}_mask.png',bbox=[local[0]+12,local[1]+8,local[0]+60,local[1]+18],source_bbox=b,annotation='manual_visual_provisional; interior rectangle only'))
    dump(out/'17905_regions.json',specs)
    src2=WORKSPACE/'nedra_yolo_expanded/pages/17363_p009.png';im=Image.open(src2).convert('RGB');b=[350,1965,900,2400];im.crop(b).save(out/'granodiorite.png')
    dump(out/'provenance.json',dict(section17905=dict(source=str(src.relative_to(WORKSPACE)),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),crop_bbox=box),granodiorite=dict(source=str(src2.relative_to(WORKSPACE)),sha256=hashlib.sha256(src2.read_bytes()).hexdigest(),crop_bbox=b),warning='These regions were visually selected for a small smoke check after training. They are not used for weight fitting. PDF17363 occurs in old-class training at other positions.'))

def main():
    torch.set_num_threads(4)
    if not (ROOT/'examples/new_types/17905_regions.json').exists():prepare()
    out=ROOT/'examples/new_types';api=AllLayersClassifier();sheet=Image.open(out/'17905_detail.png').convert('RGB');specs=json.loads((out/'17905_regions.json').read_text());records=[]
    for s in specs:
        r=api.predict_on_sheet(sheet,s['bbox'],Image.open(out/s['layer_mask']),'17905');target=next(e['class_id'] for e in api.catalog['entries'] if e['entry_id']==s['target_entry']);records.append(dict(region=s['region'],target=target,result=r,correct=(r['candidate'] or {}).get('class_id')==target))
    r=api.predict_crop(Image.open(out/'granodiorite.png'),'17363');target=next(e['class_id'] for e in api.catalog['entries'] if e['entry_id']=='F17363_24_v2');records.append(dict(region='granodiorite',target=target,result=r,correct=(r['candidate'] or {}).get('class_id')==target))
    dump(ROOT/'results/new_types_real.json',dict(total=len(records),correct=sum(r['correct'] for r in records),records=records,warning='Four provisional manually selected crops. No claim of dataset-wide accuracy. Not used to fit weights.'))
    export(records,ROOT/'results/new_types_real.xlsx')
    print(json.dumps([dict(region=r['region'],target=r['target'],candidate=r['result']['candidate'],correct=r['correct']) for r in records],ensure_ascii=False,indent=2))
if __name__=='__main__':main()
