"""Commit manually reviewed clean target textures; never reuse control crops.

New TRAIN pages 11/39/40 and VAL pages 30/35 are from PDF part 2.
Only diagnostic, complete-dash TRAIN subcrops are retained; they become native
single-frame regions. Parent grouping prevents overlapping crops counting as
independent geological examples. Validation keeps whole support regions.
"""
import hashlib,json
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;W=D.parent;SOURCE=W/'nedra_stable_windows_v2/project';CLASS='rock_c111f43faa'
SPECS=[
 ('T11','P2_p011','train',[1511,827,1850,856],'p011_silty_band'),
 ('T39','P2_p039','train',[335,1575,780,1660],'p039_silty_field'),
 ('T40A','P2_p040','train',[1537,1802,2177,1850],'p040_silty_field'),
 ('T40B','P2_p040','train',[2424,1919,3064,1967],'p040_silty_field'),
 ('T4A','18108_p004','train',[870,757,1190,821],'f18108_p004_silty_field'),
 ('T4B','18108_p004','train',[208,760,528,824],'f18108_p004_silty_field'),
 ('V30','P2_p030','val',[504,1755,1144,1823],'p030_silty_field'),
 ('V35','P2_p035','val',[1478,1671,2118,1719],'p035_silty_band'),
]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def diagnostic(im):
 a=np.asarray(im);n,lab,stats,_=cv2.connectedComponentsWithStats((a.min(2)<180).astype('uint8'),8);bars=[];dots=0
 for x,y,w,h,area in stats[1:]:
  if x<=0 or y<=0 or x+w>=im.width or y+h>=im.height:continue
  if 12<=w<=60 and h<=4 and w/max(h,1)>=6 and area>=12:bars.append([int(x),int(y),int(x+w),int(y+h)])
  if 2<=w<=12 and 2<=h<=12 and area/(w*h)>.4:dots+=1
 return bars,dots
def main():
 cv2.setNumThreads(3);inv={s['key']:s for s in json.loads((D/'work/source_inventory.json').read_text())};old=json.loads((SOURCE/'real_data/annotations.json').read_text());protected={(s['legend_part'],s['source_page']) for s in old if s['split']!='train'};records=[];parents=[]
 for folder in ['new_data/regions','new_data/review_parents']:(D/folder).mkdir(parents=True,exist_ok=True)
 for rid,key,split,box,group in SPECS:
  src=inv[key];part='2' if src['pdf']=='папка 2.pdf' else '18108';assert (part,src['page']) not in protected
  im=Image.open(W/src['file']).convert('RGB').crop(box);mask=Image.new('L',im.size,255)
  if rid=='V30':ImageDraw.Draw(mask).rectangle((400,0,452,im.height-1),fill=0)
  if rid=='V35':
   mask=Image.new('L',im.size);draw=ImageDraw.Draw(mask);draw.polygon([(0,20),(500,3),(639,3),(639,47),(140,47),(0,39)],fill=255);draw.rectangle((225,20,255,45),fill=0);draw.rectangle((544,7,576,34),fill=0)
  if rid in ['T4A','T4B']:
   # These two reviewed source areas contain blue K service labels. Exclude
   # only colored ink plus a 1px halo, and the bottom contact margin.
   a=np.asarray(im);color=(a.max(2)-a.min(2)>45)&(a.min(2)<210);color=cv2.dilate(color.astype('uint8'),np.ones((3,3),np.uint8))>0;ma=np.asarray(mask).copy();ma[color]=0;ma[-7:]=0;mask=Image.fromarray(ma)
  parentfile=D/'new_data/review_parents'/f'{rid}.png';im.save(parentfile);mask.save(parentfile.with_name(f'{rid}_mask.png'));parents.append(dict(parent_id=rid,source_key=key,pdf=src['pdf'],page=src['page'],source_file=src['file'],source_sha256=src['source_sha256'],source_bbox=box,split=split,parent_group=group,review='Native crop manually compared with P2_13. Contacts/labels excluded; provisional assistant label, not geologist approval.',file=str(parentfile.relative_to(D))))
  candidates=[]
  if split=='train':
   for x in sorted(set([*range(0,im.width-191,32),im.width-192])):
    crop=im.crop((x,0,x+192,im.height));cm=mask.crop((x,0,x+192,im.height));masked=Image.new('RGB',crop.size,'white');masked.paste(crop,mask=cm);bars,dots=diagnostic(masked)
    if bars and dots>=3:candidates.append((crop,cm,[x,0,x+192,im.height],bars))
   if len(candidates)>16:candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,16).round().astype(int)]
  else:candidates=[(im,mask,[0,0,im.width,im.height],[])]
  assert candidates,rid
  for j,(crop,m,local,bars) in enumerate(candidates):
   ident=f'SILT_{rid}_{j:02d}' if split=='train' else f'SILT_{rid}';image=D/'new_data/regions'/f'{ident}.png';mp=image.with_name(f'{ident}_mask.png');crop.save(image);m.save(mp);native=[box[0]+local[0],box[1]+local[1],box[0]+local[2],box[1]+local[3]]
   if rid=='V30':seed=[200,30,248,40]
   elif rid=='V35':seed=[300,26,348,36]
   else:seed=[max(0,(crop.width-48)//2),max(0,(crop.height-10)//2),max(0,(crop.width-48)//2)+48,max(0,(crop.height-10)//2)+10]
   ma=np.asarray(m)>=128
   if not ma[seed[1]:seed[3],seed[0]:seed[2]].all():
    opts=[]
    for yy in range(crop.height-9):
     for xx in range(crop.width-47):
      if ma[yy:yy+10,xx:xx+48].all():opts.append(((xx-seed[0])**2+(yy-seed[1])**2,[xx,yy,xx+48,yy+10]))
    assert opts,ident;seed=min(opts,key=lambda x:x[0])[1]
   records.append(dict(id=ident,split=split,legend_part=part,source_page=src['page'],source_file=src['file'],source_image_sha256=src['source_sha256'],source_bbox=native,entry_id='P2_13' if part=='2' else 'F18108_12',class_id=CLASS,name='Пески алевритистые, слабосвязанные',image=str(image.relative_to(D)),mask=str(mp.relative_to(D)),bbox=seed,parent_group=group,annotation_status='assistant_native_visual_review_provisional',mask_scope='single diagnostic native crop; support mask, not full layer segmentation',batch='clean_silty_v3',use_for_training=split=='train',audit_status='active_provisional',review_parent=rid,complete_dashes=bars,image_sha256=sha(image),mask_sha256=sha(mp)))
 assert {(r['legend_part'],r['source_page']) for r in records if r['split']=='train'}.isdisjoint({(r['legend_part'],r['source_page']) for r in records if r['split']=='val'})
 # Prevent accidental exact reuse of a pre-existing control/training crop.
 old_pixels={hashlib.sha256(Image.open(SOURCE/r['image']).convert('RGB').tobytes()).hexdigest():r['id'] for r in old}
 for r in records:assert hashlib.sha256(Image.open(D/r['image']).convert('RGB').tobytes()).hexdigest() not in old_pixels
 dump(D/'new_data/parents.json',parents);dump(D/'new_data/annotations.json',records);dump(D/'new_data/label_lock.json',dict(annotations_sha256=sha(D/'new_data/annotations.json'),parents_sha256=sha(D/'new_data/parents.json'),split_counts=dict(Counter(r['split'] for r in records)),train_sources=sorted({(r['legend_part'],r['source_page']) for r in records if r['split']=='train'}),validation_sources=[['2',30],['2',35]],new_train_parent_groups=len({r['parent_group'] for r in records if r['split']=='train'}),validation_parent_groups=2,reserved_pdf18118_not_used=True,no_old_control_crop_reused=True,windows_are_correlated_not_independent_examples=True,labels_locked_without_model_predictions=True))
 display=[]
 for r in records:
  im=Image.open(D/r['image']);im.thumbnail((640,100));display.append((r,im.copy()))
 for first in range(0,len(display),12):
  out=Image.new('RGB',(1400,6*150),'#eee');dr=ImageDraw.Draw(out)
  for j,(r,im) in enumerate(display[first:first+12]):
   x=j%2*700;y=j//2*150;dr.text((x+5,y+5),f"{r['id']} {r['split']} page {r['source_page']} parent {r['parent_group']}",fill='black');out.paste(im,(x+5,y+30))
  out.save(D/'work'/f'new_regions_review_{first//12}.jpg')
 print(json.dumps(json.loads((D/'new_data/label_lock.json').read_text()),indent=2))
if __name__=='__main__':main()
