"""Add visually reviewed page-diverse interiors. No model predictions are used as labels."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
CASES=[]
def add(src,page,eid,box):CASES.append(dict(source=str(src),page=page,entry_id=eid,preview_bbox=box))
add(18108,2,'F18108_13',[270,143,550,172])
add(18108,2,'F18108_18',[270,415,450,427])
add(18108,2,'F18108_15',[580,435,740,449])
add(18108,5,'F18108_18',[400,282,750,316])
add(18108,5,'F18108_20',[1000,403,1180,417])
add(18108,6,'F18108_18',[620,340,910,369])
add(18108,6,'F18108_13',[1100,445,1320,464])
add(18108,6,'F18108_20',[220,450,440,476])
add(18108,11,'F18108_13',[980,387,1110,409])
add(18108,11,'F18108_18',[460,565,600,582])
add(18108,11,'F18108_15',[1220,383,1390,410])
add(18108,8,'F18108_18',[250,425,430,435])
add(18108,8,'F18108_15',[1250,286,1380,299])
add(18108,16,'F18108_13',[300,356,580,382])
add(18108,16,'F18108_18',[760,397,980,407])
add(18108,16,'F18108_15',[240,448,370,460])
add(18108,23,'F18108_26',[500,320,700,366])
add(18108,25,'F18108_13',[340,132,540,149])
add(18108,29,'F18108_18',[660,398,820,408])
add(18108,29,'F18108_15',[930,404,1060,414])
add(18108,33,'F18108_15',[900,320,1090,354])
add(18108,33,'F18108_18',[230,283,430,297])
add(17363,8,'F17363_01_v2',[360,145,600,198])
add(17363,8,'F17363_02',[720,252,900,263])
add(17363,12,'F17363_24_v2',[480,630,900,690])
add(17363,14,'F17363_02',[400,246,600,255])
add(17905,5,'F17905_09',[500,390,800,401])
add(17905,5,'F17905_11',[400,644,500,658])
add(17905,5,'F17905_10',[420,615,550,626])
add(17905,5,'F17905_02',[480,263,800,277])
add(17905,8,'F17905_10',[750,307,930,319])
add(17905,8,'F17905_14',[430,333,610,344])
add(17905,12,'F17905_13',[400,460,750,477])
add(17905,14,'F17905_14',[740,475,920,490])
add(17905,14,'F17905_02',[760,284,980,292])
add(17905,14,'F17905_04',[750,414,1000,426])
add(17435,16,'F17435_16_v2',[1220,311,1310,340])
add(17435,10,'F17435_08',[720,175,810,188])
add(17435,18,'F17435_11',[500,83,660,102])
# New validation pages were fixed in split_plan.json before this annotation.
add(18108,10,'F18108_18',[1200,320,1400,338])
add(17363,17,'F17363_02',[650,293,810,308])
add(17363,17,'F17363_11',[940,362,1100,374])
add(17905,15,'F17905_10',[300,592,470,608])
add(17905,15,'F17905_14',[750,610,900,626])
add(17905,15,'F17905_02',[720,366,1000,376])
add(17435,19,'F17435_10',[1090,209,1150,228])
add(18118,18,'F18118_13',[200,65,420,98])
add(18118,18,'F18118_13',[620,266,810,283])
add(18118,18,'F18118_11',[1040,244,1230,259])
add(18118,23,'F18118_11',[300,190,510,218])
add(18118,23,'F18118_13',[990,426,1100,438])
add(18118,23,'F18118_16',[430,419,560,427])
add(18118,23,'F18118_06',[720,386,860,410])
add(18118,28,'F18118_16',[1260,688,1440,705])
add(18118,28,'F18118_11',[800,651,1000,659])
add(18118,28,'F18118_03',[800,535,1080,542])
add(18118,32,'F18118_13',[800,182,1000,202])
add(18118,32,'F18118_11',[820,130,1040,141])
add(18118,32,'F18118_16',[300,127,510,145])

REJECT={5:'Arcs rather than diagnostic block texture',10:'Mixed silt lens and duplicate page/class interior',18:'Dots only and boundary; no diagnostic grus triangles',20:'Crosses basement boundary',21:'No diagnostic sand dots; lithology/age ambiguous',24:'Sloping interbed boundary',28:'Wavy-only fragment with boundary, no grus evidence',37:'Crystalline subtype indistinct and weathering mixture',38:'Dots only; no diagnostic clay strokes',39:'Text instead of rock texture',42:'Basalt rather than clay-grus texture',46:'Crystalline basement and metamorphic boundary'}
EDIT={1:dict(preview_bbox=[430,148,550,172]),3:dict(preview_bbox=[640,435,740,449]),8:dict(preview_bbox=[350,450,440,476]),9:dict(entry_id='F18108_18'),13:dict(entry_id='F18108_18'),15:dict(preview_bbox=[760,391,980,416]),16:dict(preview_bbox=[240,448,370,455]),19:dict(entry_id='F18108_16'),25:dict(preview_bbox=[480,645,900,690]),26:dict(preview_bbox=[450,246,600,255]),29:dict(preview_bbox=[420,613,470,620]),32:dict(preview_bbox=[440,325,560,333]),34:dict(preview_bbox=[740,452,920,464]),35:dict(preview_bbox=[750,245,980,252]),41:dict(preview_bbox=[650,301,810,307]),44:dict(preview_bbox=[820,610,900,626]),45:dict(preview_bbox=[720,368,1000,375])}

REJECT.update({12:'Silt lens crosses the crop',13:'No diagnostic oval within the cropped interior',35:'Contact line and basalt, not intact tuff texture',41:'Arcs only after excluding contact; subtype ambiguous',52:'No intact diagnostic ovals',56:'Contact line and too few diagnostic tuff symbols',59:'Mixed layers along sloping contact'})
EDIT.update({1:dict(preview_bbox=[430,155,550,172]),8:dict(preview_bbox=[350,450,410,463]),15:dict(preview_bbox=[760,391,880,411]),16:dict(preview_bbox=[240,442,330,455]),26:dict(preview_bbox=[450,246,530,255]),34:dict(preview_bbox=[760,450,900,457]),47:dict(entry_id='F18118_09'),49:dict(entry_id='F18118_10'),54:dict(preview_bbox=[1260,668,1440,678]),55:dict(entry_id='F18118_06',preview_bbox=[800,654,1000,661]),57:dict(preview_bbox=[800,188,1000,202]),58:dict(entry_id='F18118_10',preview_bbox=[820,124,1040,135])})

def main():
    plan=json.loads((ROOT/'real_data/split_plan.json').read_text());catalog=json.loads((ROOT/'model/catalog.json').read_text());entries={e['entry_id']:e for e in catalog['entries']}
    specs=json.loads((ROOT/'stage1_archive/real_data/annotations.json').read_text())
    for s in specs:
        if s['split']=='test':s['split']='legacy_test'
        s['batch']='stage1'
    added=[]
    for i,s in enumerate(CASES,1):
        if i in REJECT:continue
        s={**s,**EDIT.get(i,{})};src=s['source'];pn=s['page'];e=entries[s['entry_id']];assert e['legend_part']==src
        if src=='18118':assert pn in plan['new_test_pages'];split='test'
        elif pn in plan['new_val_pages'].get(src,[]):split='val'
        else:assert pn in plan['new_train_pages'].get(src,[]);split='train'
        path=next((ROOT.parent/'tmp/diverse/pages').glob(f'{src}_p{pn:03}.*'));v=Image.open(ROOT.parent/f'tmp/diverse/previews/{src}_p{pn:03}.jpg');sheet=Image.open(path).convert('RGB');box=[round(x*a) for x,a in zip(s['preview_bbox'],[sheet.width/v.width,sheet.height/v.height]*2)]
        assert 0<=box[0]<box[2]<=sheet.width and 0<=box[1]<box[3]<=sheet.height,(i,box,sheet.size)
        crop=sheet.crop(box);rid=f'D{i:03}_{src}_p{pn:03}';out=ROOT/'real_data/regions';out.mkdir(exist_ok=True);crop.save(out/f'{rid}.png');Image.new('L',crop.size,255).save(out/f'{rid}_mask.png')
        s=dict(id=rid,batch='diverse_02',split=split,legend_part=src,source_page=pn,source_file=str(path.relative_to(ROOT.parent)),source_image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_bbox=box,preview_bbox=s['preview_bbox'],entry_id=e['entry_id'],class_id=e['class_id'],name=e['description'],image=f'real_data/regions/{rid}.png',mask=f'real_data/regions/{rid}_mask.png',bbox=[max(2,crop.width//2-24),max(2,crop.height//2-5),max(2,crop.width//2-24)+48,max(2,crop.height//2-5)+10],parent_group=f'{src}:p{pn:03}:{e["class_id"]}',annotation_status='assistant_visual_pair_review_provisional',mask_scope='native interior rectangle; not full geological layer')
        added.append(s)
    (ROOT/'real_data/annotations.json').write_text(json.dumps(specs+added,ensure_ascii=False,indent=2));(ROOT/'real_data/diverse_rejected.json').write_text(json.dumps(REJECT,ensure_ascii=False,indent=2))
    keep={Path(s[k]).name for s in specs+added for k in ('image','mask')}
    for old in (ROOT/'real_data/regions').glob('*.png'):
        if old.name not in keep:old.unlink()
    font=ImageFont.truetype('DejaVuSans.ttf',12)
    for old in (ROOT/'real_data').glob('diverse_qa_*.jpg'):old.unlink()
    for start in range(0,len(added),12):
        batch=added[start:start+12];im=Image.new('RGB',(1500,((len(batch)+2)//3)*245),'white');d=ImageDraw.Draw(im)
        for j,s in enumerate(batch):
            x=j%3*500;y=j//3*245;d.text((x+4,y+2),f'{s["id"]} {s["entry_id"]} {s["split"]}',font=font,fill='blue');real=Image.open(ROOT/s['image']);overview=real.copy();overview.thumbnail((480,70));im.paste(overview,(x+4,y+24))
            cx=max(0,(real.width-256)//2);cy=max(0,(real.height-96)//2);native=real.crop((cx,cy,min(real.width,cx+256),min(real.height,cy+96)));im.paste(native,(x+4,y+103));ref=Image.open(ROOT/entries[s['entry_id']]['symbol']);ref.thumbnail((200,96));im.paste(ref,(x+280,y+103));d.text((x+4,y+210),s['name'][:64],font=font,fill='black')
        im.save(ROOT/'real_data'/f'diverse_qa_{start//12+1:02}.jpg',quality=94)
    from collections import Counter
    print('added',len(added),dict(Counter(s['split'] for s in added)),flush=True)
if __name__=='__main__':main()
