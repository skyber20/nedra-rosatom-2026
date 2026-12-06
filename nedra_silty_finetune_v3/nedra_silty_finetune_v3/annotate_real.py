"""Reproducible manually selected native-pixel layer interiors, routed by the source legend."""
from pathlib import Path
import json,hashlib,csv
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
# Coordinates on the saved 1800 x <=1300 survey preview, NOT resized training images.
CANDIDATES=[]
def add(source,page,entry,boxes):
    for box in boxes:CANDIDATES.append(dict(source=str(source),page=page,entry_id=entry,preview_bbox=box))
add(18108,3,'F18108_13',[[230,108,760,140]])
add(18108,3,'F18108_18',[[260,275,780,338]])
add(18108,3,'F18108_12',[[400,402,700,414]])
add(18108,3,'F18108_20',[[650,500,850,540]])
add(18108,13,'F18108_12',[[230,654,400,671]])
add(18108,13,'F18108_13',[[240,702,400,716]])
add(18108,13,'F18108_15',[[500,773,650,787]])
add(18108,21,'F18108_12',[[290,285,650,315]])
add(18108,21,'F18108_15',[[280,332,600,345]])
add(18108,21,'F18108_20',[[300,385,700,440]])
add(18108,31,'F18108_18',[[250,335,500,358]])
add(18108,31,'F18108_13',[[250,140,500,215]])
add(18108,31,'F18108_20',[[380,421,550,440]])
add(18108,7,'F18108_18',[[870,324,1030,345]])
add(17363,1,'F17363_02',[[300,151,600,161]])
add(17363,1,'F17363_10',[[310,264,700,279]])
add(17363,9,'F17363_24_v2',[[125,610,240,680]])
add(17363,10,'F17363_11',[[1040,480,1150,494]])
add(17363,13,'F17363_02',[[70,250,130,270]])
add(17905,3,'F17905_02',[[350,226,600,238]])
add(17905,3,'F17905_09',[[370,410,600,423]])
add(17905,3,'F17905_08',[[370,607,580,620]])
add(17905,3,'F17905_11',[[690,747,820,772]])
add(17905,7,'F17905_02',[[270,104,540,113]])
add(17905,7,'F17905_08',[[270,320,500,335]])
add(17905,9,'F17905_10',[[660,250,780,259]])
add(17905,9,'F17905_09',[[373,274,433,283]])
add(17905,9,'F17905_14',[[517,282,600,290]])
add(17905,13,'F17905_12',[[720,340,950,355]])
# Development validation: no rectangles/windows from PDF17435 are added to training.
add(17435,3,'F17435_08',[[300,214,500,225]])
add(17435,7,'F17435_05',[[470,178,680,190]])
add(17435,12,'F17435_05',[[900,205,1000,235]])
add(17435,12,'F17435_05',[[250,205,400,220]])
add(17435,17,'F17435_05',[[800,116,920,131]])
# Reserved real-image test: PDF18118 is absent from NEW real-image training and calibration.
add(18118,3,'F18118_11',[[220,86,460,130]])
add(18118,3,'F18118_10',[[980,288,1200,299]])
add(18118,3,'F18118_16',[[980,311,1130,325]])
add(18118,7,'F18118_10',[[780,230,1000,280]])
add(18118,7,'F18118_16',[[800,352,970,365]])
add(18118,7,'F18118_11',[[850,386,1000,396]])
add(18118,15,'F18118_11',[[500,190,670,207]])
add(18118,15,'F18118_13',[[1040,286,1150,316]])
add(18118,15,'F18118_12',[[550,179,650,189]])
add(18118,21,'F18118_10',[[700,385,900,420]])
add(18118,21,'F18118_13',[[700,457,840,466]])
add(18118,30,'F18118_10',[[820,764,1000,780]])
add(18118,30,'F18118_13',[[850,802,940,814]])
add(17435,21,'F17435_10',[[700,170,850,195]])
add(17435,3,'F17435_04',[[300,90,550,140]])
add(17435,12,'F17435_04',[[900,205,1000,235]])
add(18118,15,'F18118_11',[[700,211,900,224]])

# Rejected or corrected after comparing native crops with their source legend.
REJECT={3:'Crosses a layer boundary',6:'Boundary and chemical labels; no identifiable triangle',8:'Ordinary dots without diagnostic silt strokes',9:'Crosses two layers',12:'Fine dot fill; geological subtype ambiguous',18:'Dashed boundary; missing diagnostic wavy pattern',22:'Dots only; no diagnostic silt strokes',29:'Mixed red ore boundary; insufficient diagnostic dots',30:'Ordinary sand, not clayey sand',31:'Silt without diagnostic supes dots',32:'Silt without diagnostic supes dots',33:'Water line and silt; not supes',34:'Mixed lens and layer boundary',41:'Mixed lens and layer boundary',43:'Mixed lens and layer boundary',45:'Layer too thin to keep intact diagnostic symbols',47:'Crosses basement boundary'}
EDIT={
5:dict(preview_bbox=[250,655,330,670]),7:dict(preview_bbox=[530,773,650,782]),
10:dict(preview_bbox=[330,395,430,440]),13:dict(preview_bbox=[430,423,550,440]),
14:dict(preview_bbox=[900,325,1030,343]),19:dict(preview_bbox=[70,250,105,270]),
20:dict(preview_bbox=[350,228,600,237]),21:dict(preview_bbox=[370,412,600,423]),
24:dict(preview_bbox=[270,106,540,112]),25:dict(preview_bbox=[350,323,500,335]),
26:dict(preview_bbox=[660,250,750,256]),36:dict(preview_bbox=[1080,269,1250,278]),
37:dict(entry_id='F18118_13',preview_bbox=[1000,314,1120,321]),
38:dict(entry_id='F18118_06'),39:dict(preview_bbox=[800,355,940,367]),
40:dict(preview_bbox=[790,380,1040,399]),44:dict(entry_id='F18118_06',preview_bbox=[700,385,780,420]),
46:dict(entry_id='F18118_06',preview_bbox=[840,767,960,775])}

REJECT.update({46:'Boundary rather than an intact silt interior',48:'Mixed wavy-grus lenses; subtype ambiguous'})
REJECT[5]='The only clear line is a logging overlay, not a diagnostic lithology stroke'
REJECT[51]='Native height after boundary erosion is below the 20-pixel inference minimum'
EDIT[10]=dict(preview_bbox=[330,395,380,440])
EDIT[24]=dict(preview_bbox=[270,106,500,111])
EDIT.update({37:dict(entry_id='F18118_13',preview_bbox=[1000,313,1060,321]),39:dict(preview_bbox=[800,358,900,366]),40:dict(preview_bbox=[790,382,1040,396]),51:dict(preview_bbox=[700,211,900,219])})

def main():
    root=ROOT/'real_data';root.mkdir(exist_ok=True);catalog=json.loads((ROOT/'model/catalog.json').read_text());entries={e['entry_id']:e for e in catalog['entries']}
    for old in root.glob('qa_*.jpg'):old.unlink()
    records=[];last_file=None;sheet=None
    for i,s in enumerate(CANDIDATES):
        if i+1 in REJECT:continue
        s={**s,**EDIT.get(i+1,{})}
        entry=entries[s['entry_id']];assert entry['legend_part']==s['source']
        file=next((ROOT.parent/'tmp/real_regions/pages').glob(f"{s['source']}_p{s['page']:03}.*"));preview=ROOT.parent/f"tmp/real_regions/previews/{s['source']}_p{s['page']:03}.jpg"
        if file!=last_file:
            sheet=Image.open(file).convert('RGB');last_file=file
        with Image.open(preview) as p:pw,ph=p.size
        box=[round(v*scale) for v,scale in zip(s['preview_bbox'],[sheet.width/pw,sheet.height/ph]*2)]
        crop=sheet.crop(box);rid=f"R{i+1:03}_{s['source']}_p{s['page']:03}";folder=root/'regions';folder.mkdir(exist_ok=True);image=folder/f'{rid}.png';crop.save(image)
        mask=Image.new('L',crop.size,255);maskfile=folder/f'{rid}_mask.png';mask.save(maskfile)
        split='test' if s['source']=='18118' else 'val' if s['source']=='17435' or (s['source'],s['page']) in {('18108',7),('17905',3)} else 'train'
        records.append(dict(id=rid,split=split,legend_part=s['source'],source_page=s['page'],source_file=str(file.relative_to(ROOT.parent)),source_image_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),source_bbox=box,
          preview_bbox=s['preview_bbox'],entry_id=s['entry_id'],class_id=entry['class_id'],name=entry['description'],image=str(image.relative_to(ROOT)),mask=str(maskfile.relative_to(ROOT)),
          bbox=[max(2,crop.width//2-24),max(2,crop.height//2-5),max(2,crop.width//2-24)+48,max(2,crop.height//2-5)+10],
          parent_group=f"{s['source']}:p{s['page']:03}:{entry['class_id']}",annotation_status='assistant_visual_pair_review_provisional',mask_scope='interior rectangle; not full geological layer'))
    (root/'annotations.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    (root/'rejected.json').write_text(json.dumps(REJECT,ensure_ascii=False,indent=2))
    keep={Path(r[k]).name for r in records for k in ('image','mask')}
    for old in (root/'regions').glob('*.png'):
        if old.name not in keep:old.unlink()
    # Each QA tile shows the real crop at native scale (or reduced to fit) alongside its source legend.
    font=ImageFont.truetype('DejaVuSans.ttf',12)
    for start in range(0,len(records),12):
        subset=records[start:start+12];montage=Image.new('RGB',(1500,((len(subset)+2)//3)*235),'white');d=ImageDraw.Draw(montage)
        for j,r in enumerate(subset):
            x=j%3*500;y=j//3*235;d.text((x+4,y+2),f"{r['id']} {r['entry_id']} {r['split']}",font=font,fill='blue')
            image=Image.open(ROOT/r['image']);image.thumbnail((480,120));montage.paste(image,(x+5,y+26))
            ref=Image.open(ROOT/entries[r['entry_id']]['symbol']);ref.thumbnail((200,68));montage.paste(ref,(x+5,y+155));d.text((x+210,y+156),r['name'][:35],font=font,fill='black')
        path=root/f'qa_{start//12+1:02}.jpg';montage.save(path,quality=94)
    print('candidates',len(records),dict(Counter(r['split'] for r in records)))
if __name__=='__main__':main()
