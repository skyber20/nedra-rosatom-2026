"""Expand every approved legend entry; never confuse augmented views with new source examples."""
import csv, hashlib, json, re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
ROOT=Path(__file__).resolve().parent

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

# Fractions of the supplied swatch. These annotations remove numbers and dividers.
# Variant labels are transcribed from the numbered legend, not guessed from appearance.
SPLITS={}
def add(ids,mode,names):
    for key in ids.split():SPLITS[key]=(mode,names)
add('P1_05','diagonal_down',['Пепловые туфы','Туфопески'])
add('P2_05 F18108_05','diagonal_up',['Пепловые туфы','Туфопески'])
add('F18118_04','diagonal_up',['Пепловые туфы (примесь)','Туфопески'])
add('P2_02','diagonal_up',['Базальты крупнопористые, пузырчатые, иногда шлаковидные','Базальты мелкопористые'])
add('P3_01 F17363_01','columns',['Базальты массивные тонкозернистые и скрытокристаллические','Базальты тонко- и мелкопористые','Базальты крупнопористые, пузыристые, шлаковидные'])
add('F17435_01 F17905_01','columns',['Базальты массивные тонкозернистые и скрытокристаллические','Базальты крупнопористые, пузыристые, шлаковидные'])
add('F17363_13','columns_bottom',['Базальты массивные','Базальты пористые, миндалекаменные'])
add('F18108_19','diagonal_up',['Базальты нижнего мела массивные','Базальты нижнего мела пористые, миндалекаменные'])
add('P3_27 F17363_24 F17435_16 F17905_20','crosses',['Диориты','Гранодиориты'])
add('P3_28 F17363_25','dykes',['Жилы, дайки кислого состава (микрограниты, фельзиты)','Жилы, дайки среднего и основного состава'])
add('P3_16','rows',['Линзы и прослойки дресвы и гравия','Линзы и прослойки глин','Линзы и прослойки песков','Линзы и прослойки алевритов'])
add('F17905_15','rows',['Линзы и прослойки алевритов','Линзы и прослойки глин'])

ALIASES={
 'basalt_dense':['Базальты массивные тонкозернистые и скрытокристаллические'],
 'metamorph_sandstone':['Песчаники метаморфизованные'],
 'weathered_basement':['Коры выветривания пород кристаллического фундамента'],
 'sand_varigrained':['Пески, песчаники разнозернистые слабосвязанные'],
 'granite_leucocratic':['Граниты лейкократовые, в основном крупнозернистые, часто порфировидные, преимущественно роговообманковые']}

def key(s):return re.sub(r'\s+',' ',s.strip().casefold().replace('ё','е'))

def variant_image(image,mode,i,n):
    w,h=image.size; mask=Image.new('L',(w,h),0);d=ImageDraw.Draw(mask)
    def rect(box):d.rectangle(tuple(round(a*b) for a,b in zip(box,(w,h,w,h))),fill=255)
    if mode=='reference':rect((.015,.025,.985,.975))
    elif mode in ('diagonal_up','diagonal_down'):
        if mode=='diagonal_up':points=[(0,0),(w,0),(0,h)] if i==0 else [(w,0),(w,h),(0,h)]
        else:points=[(0,0),(0,h),(w,h)] if i==0 else [(0,0),(w,0),(w,h)]
        d.polygon(points,fill=255)
        # Exclude the line and legend number positions on both sides.
        mask=mask.filter(ImageFilter.MinFilter(9));d=ImageDraw.Draw(mask)
        d.line((0,h,w,0) if mode=='diagonal_up' else (0,0,w,h),fill=0,width=9)
        d.rectangle((0,int(.62*h),int(.13*w),h),fill=0)
        d.rectangle((int(.82*w),0,w,int(.43*h)),fill=0)
        d.rectangle((int(.87*w),int(.65*h),w,h),fill=0)
        if w<140 and mode=='diagonal_up':
            d.rectangle((int(.43*w),int(.74*h),int(.68*w),h),fill=0)
    elif mode.startswith('columns'):
        top=.23 if mode=='columns' else .02;bottom=.99 if mode=='columns' else .78
        rect((i/n+.005,top,(i+1)/n-.005,bottom))
        # Dividing rules span the full swatch; basalt stems do not.
        for x in np.flatnonzero((np.asarray(image.convert('L'))<180).mean(0)>.75):
            d.rectangle((max(0,int(x)-2),0,min(w,int(x)+2),h),fill=0)
    elif mode=='crosses':rect((i*.5+.035,.02,i*.5+.465,.60))
    elif mode=='dykes':rect((.15 if i==0 else .66,.05,.45 if i==0 else .98,.92))
    elif mode=='rows':rect((.15,i/n+.04,.98,(i+1)/n-.025))
    else:raise ValueError(mode)
    box=mask.getbbox(); image=image.convert('RGB');out=Image.new('RGB',image.size,'white');out.paste(image,(0,0),mask)
    return out.crop(box),mask

def augment(image,seed,variant=0):
    rng=np.random.default_rng(seed)
    scale=float(rng.uniform(.75,1.8));w=max(8,round(image.width*scale));h=max(6,round(image.height*scale))
    tile=image.resize((w,h),Image.Resampling.BICUBIC)
    ww=int(rng.choice([96,144,192]));hh=int(rng.choice([32,48,64,96]));canvas=Image.new('RGB',(ww+w*2,hh+h*2),'white')
    for y in range(0,canvas.height,h):
        for x in range(0,canvas.width,w):canvas.paste(tile,(x,y))
    x=int(rng.integers(0,w));y=int(rng.integers(0,h));canvas=canvas.crop((x,y,x+ww,y+hh))
    canvas=ImageEnhance.Contrast(canvas).enhance(float(rng.uniform(.85,1.2)))
    if variant%3==1:
        # Real sections have pale lithology fills absent from most legend boxes.
        bg=np.array([(232,246,249),(249,249,225),(236,236,236)][int(rng.integers(0,3))],dtype=np.float32)
        gray=np.asarray(canvas.convert('L'),dtype=np.float32)/255.
        canvas=Image.fromarray(np.clip(gray[:,:,None]*bg,0,255).astype(np.uint8))
    if variant%4==1:canvas=canvas.filter(ImageFilter.GaussianBlur(.25))
    output=Image.new('RGB',(192,192),'white');output.paste(canvas,((192-ww)//2,(192-hh)//2));return output

def main():
    rows=list(csv.DictReader((ROOT/'legends/catalog.csv').open(encoding='utf-8-sig')))
    old=json.loads((ROOT/'baseline_v4/model/lithology/classes.json').read_text())
    # Preserve checkpoint output order exactly for the eight existing classes.
    old_order=['basalt_dense','clay','metamorph_sandstone','sand_varigrained','silt','weathered_basement','tuff_coarse','granite_leucocratic']
    names=old_order.copy();classes={k:dict(name=old[k]['name'],origin='v4') for k in names}
    lookup={key(v['name']):k for k,v in old.items()}
    for k,values in ALIASES.items():
        for v in values:lookup[key(v)]=k
    entries=[];manifest=[]
    for row in rows:
        image=Image.open(ROOT/'legends'/row['sample']).convert('RGB')
        if row['id']=='P3_16':
            # Supplied sample accidentally ends before row 4. Recover it from the same approved sheet.
            row.update(left='178',top='1813',right='316',bottom='1896')
            with Image.open(ROOT/'legends'/row['source']) as sheet:
                image=sheet.crop(tuple(int(row[c]) for c in ('left','top','right','bottom'))).convert('RGB')
        mode,descriptions=SPLITS[row['id']] if row['use']=='split_required' else ('reference',[row['description']])
        for i,desc in enumerate(descriptions):
            cls=lookup.get(key(desc))
            if cls is None:
                cls='rock_'+hashlib.sha256(key(desc).encode()).hexdigest()[:10];lookup[key(desc)]=cls
                names.append(cls);classes[cls]=dict(name=desc,origin='legend_only')
            eid=row['id']+(f'_v{i+1}' if len(descriptions)>1 else '')
            cropped,mask=variant_image(image,mode,i,len(descriptions))
            out=ROOT/'dataset/symbols'/f'{eid}.png';out.parent.mkdir(parents=True,exist_ok=True);cropped.save(out)
            mp=ROOT/'dataset/masks'/f'{eid}.png';mp.parent.mkdir(parents=True,exist_ok=True);mask.save(mp)
            dark=int((np.asarray(cropped).min(2)<180).sum())
            if dark<3:raise ValueError(f'Empty symbol: {eid}')
            entry=dict(entry_id=eid,parent_legend_id=row['id'],class_id=cls,legend_part=row['part'],description=desc,
                original_description=row['description'],variant=i+1 if len(descriptions)>1 else None,section=row['section'],
                split_mode=mode,symbol=str(out.relative_to(ROOT)),mask=str(mp.relative_to(ROOT)),dark_pixels=dark,
                source_pdf=row['pdf'],source_page=row['page'],source_bbox=[int(row[c]) for c in ('left','top','right','bottom')],
                requires_geometry=mode in ('rows','dykes') or any(s in desc.lower() for s in ('дайк','жилы','линзы','прослойки')))
            entries.append(entry)
            for split,count,offset in [('train',32,0),('synthetic_val',8,1000),('synthetic_test',8,2000)]:
                for j in range(count):
                    seed=int(hashlib.sha256(f'{eid}:{offset+j}:all_v4'.encode()).hexdigest()[:8],16)
                    im=augment(cropped,seed,j);path=ROOT/'dataset'/split/eid/f'{j:03}.png';path.parent.mkdir(parents=True,exist_ok=True);im.save(path)
                    manifest.append(dict(file=str(path.relative_to(ROOT)),entry_id=eid,class_id=cls,legend_part=row['part'],split=split,seed=seed,parent_source=row['id']))
    dump(ROOT/'model/catalog.json',dict(version='v4_all_layers',class_order=names,classes=classes,entries=entries,source_legend_parts=sorted({r['part'] for r in rows})))
    with (ROOT/'dataset/manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(manifest[0]));wr.writeheader();wr.writerows(manifest)
    dump(ROOT/'dataset/summary.json',dict(original_legend_entries=len(rows),expanded_entries=len(entries),classes=len(names),augmented_views=len(manifest),
        synthetic_split_warning='The same legend cell is used in train/val/test with different deterministic transformations. These splits measure augmentation robustness, NOT independent section accuracy.',
        entries_by_part={p:sum(e['legend_part']==p for e in entries) for p in sorted({r['part'] for r in rows})}))
    print((ROOT/'dataset/summary.json').read_text())
if __name__=='__main__':main()
