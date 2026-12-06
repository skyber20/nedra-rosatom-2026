"""Data integrity and mask semantics checks; no accuracy measurement."""
import csv, hashlib, json, sys, unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from mask_support import seeded_component

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline_v4'))
from stable_windows import image_windows,load_config

class MaskAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs=json.loads((ROOT/'real_data/annotations.json').read_text())
        cls.original={s['id']:s for s in json.loads((ROOT/'audit/original_annotations.json').read_text())}
        with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:
            cls.rows=list(csv.DictReader(f))
        cls.specs=[s for s in cls.specs if s['id'] in cls.original]
        cls.rows=[r for r in cls.rows if r['region'] in cls.original]
        cls.byid={s['id']:s for s in cls.specs}

    def test_inventory_coordinates_and_splits_preserved(self):
        self.assertEqual(set(self.byid),set(self.original));self.assertEqual(len(self.specs),70)
        pages={}
        for s in self.specs:
            for key in ('split','source_bbox','source_page','source_image_sha256','legend_part','image'):
                self.assertEqual(s[key],self.original[s['id']][key])
            key=(s['legend_part'],s['source_page'])
            self.assertEqual(pages.setdefault(key,s['split']),s['split'])
            if s['legend_part']=='18118':self.assertIn(s['split'],('test','legacy_test'))

    def test_labels_and_explicit_basalt_correction(self):
        es={e['entry_id']:e for e in json.loads((ROOT/'model/catalog.json').read_text())['entries']}
        changed=[]
        for s in self.specs:
            e=es[s['entry_id']];self.assertEqual(s['class_id'],e['class_id']);self.assertEqual(s['legend_part'],e['legend_part'])
            if s['entry_id']!=self.original[s['id']]['entry_id']:changed.append(s['id'])
        self.assertEqual(changed,['D023_17363_p008'])
        self.assertEqual(self.byid[changed[0]]['entry_id'],'F17363_01_v3')

    def test_masks_binary_dimensioned_and_only_exclude(self):
        for s in self.specs:
            with Image.open(ROOT/s['image']) as im, Image.open(ROOT/s['mask']) as original_mask:
                self.assertEqual(im.size,original_mask.size)
                m=original_mask.copy()
            a=np.array(m);before=np.array(Image.open(ROOT/'audit/original_masks'/Path(s['mask']).name))
            self.assertLessEqual(set(np.unique(a)),{0,255});self.assertTrue(np.all(a<=before))
            if s['audit_status']!='quarantined':
                l,t,r,b=s['bbox'];self.assertTrue((a[t:b,l:r]==255).all())
                self.assertTrue(np.array(seeded_component(m,s['bbox'])).any())

    def test_quarantine_and_train_flag(self):
        used={r['region'] for r in self.rows}
        for s in self.specs:
            active=s['audit_status']!='quarantined'
            self.assertEqual(s['id'] in used,active)
            self.assertEqual(s['use_for_training'],active and s['split']=='train')
        self.assertEqual(sum(s['audit_status']=='quarantined' for s in self.specs),11)

    def test_manifest_hashes_bounds_coordinates_and_mask_support(self):
        masks={}
        for row in self.rows:
            s=self.byid[row['region']];im=Image.open(ROOT/row['file']).convert('RGB')
            self.assertEqual(im.size,(192,192));self.assertEqual(row['sha256'],hashlib.sha256(im.tobytes()).hexdigest())
            l,t,r,b=json.loads(row['bbox']);g=json.loads(row['source_bbox']);x,y,_,_=s['source_bbox']
            self.assertEqual(g,[l+x,t+y,r+x,b+y]);self.assertGreaterEqual(r-l,48);self.assertGreaterEqual(b-t,20)
            if s['id'] not in masks:masks[s['id']]=np.array(seeded_component(Image.open(ROOT/s['mask']),s['bbox']))>0
            m=masks[s['id']];self.assertTrue(0<=l<r<=m.shape[1] and 0<=t<b<=m.shape[0])
            self.assertGreaterEqual(m[t:b,l:r].mean(),load_config().min_coverage)
            self.assertEqual(row['class_id'],s['class_id']);self.assertEqual(row['split'],s['split'])

    def test_no_exact_windows_shared_across_splits(self):
        seen={}
        for r in self.rows:self.assertEqual(seen.setdefault(r['sha256'],r['split']),r['split'])

    def test_seed_selects_only_intended_component(self):
        m=Image.new('L',(250,100));d=ImageDraw.Draw(m);d.rectangle((0,0,79,99),fill=255);d.rectangle((120,0,249,99),fill=255)
        a=np.array(seeded_component(m,[10,10,58,20]));self.assertTrue((a[:,:80]==255).all());self.assertFalse(a[:,80:].any())
        self.assertFalse(np.array(seeded_component(m,[80,10,110,20])).any())
        with self.assertRaises(ValueError):seeded_component(m,[-1,0,48,10])

    def test_reconstruction_matches_prepared_windows(self):
        # Hole, full-width contact trim, and relocated seed are materially different cases.
        for rid in ('R002_18108_p003','R020_17905_p003','D017_18108_p023','D023_17363_p008'):
            s=self.byid[rid];im=Image.open(ROOT/s['image']).convert('RGB');m=seeded_component(Image.open(ROOT/s['mask']),s['bbox'])
            windows=image_windows(im,m,dict(split='inference'));rows=[r for r in self.rows if r['region']==rid]
            self.assertEqual(len(windows),len(rows))
            for (patch,box),row in zip(windows,rows):
                self.assertEqual(list(box),json.loads(row['bbox']));self.assertEqual(hashlib.sha256(patch.tobytes()).hexdigest(),row['sha256'])

if __name__=='__main__':unittest.main()
