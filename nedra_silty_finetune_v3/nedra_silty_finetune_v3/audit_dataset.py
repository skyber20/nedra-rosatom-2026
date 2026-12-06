"""Reproducible first visual audit; no model predictions used as labels.

Run from this directory: python audit_dataset.py
Coordinates in RULES refer to the reviewed image resized to width <= 1000.
Native source images are never modified. Exclusion rectangles are conservative.
"""
import csv, hashlib, html, json, shutil, sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from mask_support import seeded_component

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'baseline_v4'))
from windows import image_windows

# Rectangles are half-open; rules were chosen visually, independently of scores.
RECTS = {
 'R020': [(0,0,843,5)],
 'R025': [(0,20,85,61),(285,0,365,27),(529,29,605,59)],
 'R038': [(158,7,207,25),(493,30,541,49),(272,64,318,83),(84,135,132,155),(661,93,711,114)],
 'R042': [(0,8,155,44)],
 'R044': [(3,28,58,49)],
 'R049': [(509,153,566,171)],
 'R050': [(0,0,644,25),(550,24,644,52),(174,121,226,142)],
 'D001': [(0,0,621,2)],
 'D002': [(895,0,932,5)],
 'D009': [(0,38,22,48)],
 'D011': [(0,0,104,42)],
 'D014': [(45,17,128,61)],
 'D017': [(223,32,329,75),(0,111,20,127)],
 'D019': [(804,36,874,55)],
 'D022': [(0,0,487,7),(215,3,269,21)],
 'D025': [(540,77,655,107)],
 'D027': [(0,26,65,36)],
 'D040': [(121,0,191,25)],
 'D048': [(346,0,435,34)],
 'D049': [(153,0,260,36),(0,46,736,58)],
 'D053': [(91,35,139,55),(187,13,283,58),(346,45,400,64)],
}
COLOR_REVIEWED = {'R002','R004','R038','R042','R044','D057'}
QUARANTINE = {
 'R039': '27px high; arrow and line leave too little clean diagnostic texture',
 'R040': '47px high; long line, arrows and markers; diagnostic glyph support uncertain',
 'D004': 'Ovals and repeated triangles coexist; single legend class needs source-context review',
 'D006': 'Ovals and repeated triangles coexist; single legend class needs source-context review',
 'D016': 'Thin crop crossed by red overlay and colored marks; too few complete lithology glyphs',
 'D034': '37px high crop crosses a sloping contact between textures',
 'D045': '30px high crop crossed by contact; insufficient clean height',
 'D051': '38px high crop crossed by sloping line and colored overlay',
 'D054': '32px high crop crosses contact; mixed symbols on either side',
 'D055': '23px high crop includes contact and foreign texture at upper edge',
 'D058': '30px high crop between sloping contacts and arrows; insufficient clean height',
}

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def make_seed(mask, old):
    a = np.asarray(mask) > 0
    l,t,r,b = old
    if a[t:b,l:r].all():
        return old
    # Nearest wholly valid 48x10 seed; no image/model-dependent selection.
    v = cv2.boxFilter(a.astype(np.float32), -1, (48,10), normalize=False,
                      anchor=(0,0), borderType=cv2.BORDER_CONSTANT)
    ys,xs = np.where(v[:max(0,a.shape[0]-9), :max(0,a.shape[1]-47)] >= 479.99)
    if not len(xs):
        raise ValueError('No clean seed')
    j = np.argmin((xs-l)**2 + (ys-t)**2)
    return [int(xs[j]),int(ys[j]),int(xs[j]+48),int(ys[j]+10)]

def main():
    out = ROOT/'audit'; out.mkdir(exist_ok=True)
    original = out/'original_annotations.json'
    if not original.exists(): shutil.copy2(ROOT/'real_data/annotations.json',original)
    specs = json.loads(original.read_text())
    catalog = json.loads((ROOT/'model/catalog.json').read_text())
    entries = {e['entry_id']:e for e in catalog['entries']}
    original_masks = out/'original_masks'; original_masks.mkdir(exist_ok=True)
    gallery = out/'overlays'; gallery.mkdir(exist_ok=True)
    all_rows, changes, cards = [], [], []
    active_splits, quarantined_splits = Counter(),Counter()
    for s in specs:
        rid = s['id']; key = rid.split('_')[0]
        im = Image.open(ROOT/s['image']).convert('RGB')
        mask_path = ROOT/s['mask']; backup = original_masks/mask_path.name
        if not backup.exists(): shutil.copy2(mask_path,backup)
        m = np.array(Image.open(backup).convert('L')).copy()
        before = dict(entry_id=s['entry_id'],class_id=s['class_id'],name=s['name'],bbox=s['bbox'])
        edits = []
        if key == 'D023':
            e = entries['F17363_01_v3']
            s.update(entry_id=e['entry_id'], class_id=e['class_id'],name=e['description'],
                     parent_group=f"{s['legend_part']}:p{s['source_page']:03}:{e['class_id']}")
            edits.append('label corrected: native hollow pore circle matches variant 3, not solid-dot variant 2')
        active = key not in QUARANTINE
        if active:
            scale = min(1,1000/im.width)
            for box in RECTS.get(key,[]):
                l,t,r,b = [round(v/scale) for v in box]
                m[max(0,t):min(im.height,b), max(0,l):min(im.width,r)] = 0
            if key in RECTS: edits.append('visually reviewed contact/text/arrow rectangles excluded')
            if key in COLOR_REVIEWED:
                a = np.array(im).astype(np.int16)
                colored = ((a.max(2)-a.min(2)) > 95) & (a.min(2) < 170)
                if key == 'R004':
                    # This white-background crop has faint cyan overlay diamonds.
                    # The lower threshold is NOT applied to yellow/green layer fills.
                    colored = ((a.max(2)-a.min(2)) > 35) & (a.min(2) < 235)
                colored = cv2.dilate(colored.astype(np.uint8),np.ones((5,5),np.uint8))>0
                m[colored] = 0
                edits.append('saturated overlay ink excluded in visually reviewed crop; pale fill retained')
            mask = Image.fromarray(m)
            try:
                seed = make_seed(mask,s['bbox'])
                component = seeded_component(mask,seed)
                windows = image_windows(im,component,dict(split='inference'))
                if not windows: raise ValueError('No usable windows after conservative masking')
            except ValueError as exc:
                active = False
                reason = str(exc)
            else:
                s['bbox'] = seed
        else: reason = QUARANTINE[key]
        # Preserve reviewed exclusions even when extraction fails; never synthesize texture.
        Image.fromarray(m).save(mask_path)
        s['use_for_training'] = bool(active and s['split']=='train')
        s['audit_status'] = 'active_provisional' if active else 'quarantined'
        s['audit_reason'] = '; '.join(edits) if active else reason
        s['annotation_status'] = 'visual_audit_provisional_not_expert_approved'
        s['mask_scope'] = 'interior support with artifact exclusions; NOT full layer segmentation'
        s['audit_original'] = before
        if active:
            active_splits[s['split']] += 1
            for i,(patch,box) in enumerate(windows):
                path=ROOT/'real_data/windows'/s['split']/rid/f'{i:03}.png'
                path.parent.mkdir(parents=True,exist_ok=True);patch.save(path)
                g = [box[0]+s['source_bbox'][0],box[1]+s['source_bbox'][1],box[2]+s['source_bbox'][0],box[3]+s['source_bbox'][1]]
                all_rows.append(dict(file=path.relative_to(ROOT).as_posix(),region=rid,parent_group=s['parent_group'],class_id=s['class_id'],entry_id=s['entry_id'],legend_part=s['legend_part'],source_page=s['source_page'],split=s['split'],bbox=json.dumps(box),source_bbox=json.dumps(g),sha256=hashlib.sha256(patch.tobytes()).hexdigest()))
        else: quarantined_splits[s['split']] += 1
        changed = int(np.sum(m != np.asarray(Image.open(backup))))
        rec = dict(region=rid,split=s['split'],status=s['audit_status'],reason=s['audit_reason'],entry_before=before['entry_id'],entry_after=s['entry_id'],mask_changed_pixels=changed,mask_coverage=float((m>0).mean()),seed_changed=s['bbox']!=before['bbox'],windows=sum(r['region']==rid for r in all_rows))
        changes.append(rec)
        a = np.array(im).copy(); invalid=m<128
        a[invalid]=(a[invalid]*.25+np.array([255,0,80])*.75).astype(np.uint8)
        overlay=Image.fromarray(a);overlay.thumbnail((1000,350));overlay.save(gallery/f'{rid}.png')
        ref = entries[s['entry_id']]['symbol']
        cards.append(f'<article class="{s["audit_status"]}"><h3>{html.escape(rid)} · {s["split"]}</h3><p>{html.escape(s["name"])} · {s["entry_id"]}</p><p>{html.escape(s["audit_reason"] or "No visible mismatch found at this pass; provisional")}</p><p>Original</p><img src="../{s["image"]}"><p>Mask exclusions: pink</p><img src="overlays/{rid}.png"><p>Legend reference</p><img class="ref" src="../{ref}"><p>{rec["windows"]} windows; active={active}</p></article>')
        context=out/'source_context'/f'{rid}.jpg'
        if context.exists():
            cards[-1]=cards[-1].replace('</article>',f'<p>Контекст исходного разреза; красная рамка — кроп</p><img src="source_context/{rid}.jpg"></article>')
    keep={r['file'] for r in all_rows}
    for p in (ROOT/'real_data/windows').rglob('*.png'):
        if p.relative_to(ROOT).as_posix() not in keep:p.unlink()
    # Original embedding cache refers to unmasked crops/old labels and is invalid now.
    (ROOT/'real_data/features.npz').unlink(missing_ok=True)
    dump(ROOT/'real_data/annotations.json',specs)
    with (ROOT/'real_data/manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    dump(out/'changes.json',changes)
    with (out/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
    summary=dict(inventory_regions=len(specs),active_by_split=dict(active_splits),quarantined_by_split=dict(quarantined_splits),windows_by_split=dict(Counter(r['split'] for r in all_rows)),label_corrections=sum(r['entry_before']!=r['entry_after'] for r in changes),changed_masks=sum(r['mask_changed_pixels']>0 for r in changes),new_real_train_classes=len({s['class_id'] for s in specs if s['use_for_training']}),expert_approved=False,weights_updated=False,reference_bank_updated=False,full_layer_masks=False,benchmark_note='Audit has seen held-out images. Revised test denominators are not the original benchmark. No new accuracy claim. Keep original benchmark results as historical only.')
    dump(out/'summary.json',summary);dump(ROOT/'real_data/summary.json',summary)
    page='<meta charset="utf-8"><title>Label and mask audit</title><style>body{font:16px sans-serif;max-width:1100px;margin:auto}article{border:1px solid #ccc;padding:15px;margin:20px 0}img{display:block;max-width:100%;image-rendering:auto}.ref{max-width:280px}.quarantined{border:3px solid #b66;background:#fff5f5}pre{white-space:pre-wrap}</style><h1>Проверка меток и масок</h1><p>Розовый: исключённые пиксели. Белая маска разрешает использование пикселей. Это маски внутренних областей, а не полные маски геологических слоёв. Разметка предварительная; нужна проверка специалиста. Веса и банк эталонов не обновлены.</p><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards)
    (out/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
