"""Integration invariants, not lithology accuracy measurements."""
import csv,hashlib,json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from all_layers import AllLayersClassifier,ROOT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class ConnectedDatasetTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(4);cls.api=AllLayersClassifier();cls.specs=json.loads((ROOT/'real_data/annotations.json').read_text());cls.byid={s['id']:s for s in cls.specs}
  with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:cls.rows=list(csv.DictReader(f))
 def test_bank_has_only_explicit_active_train_support(self):
  train=[r for r in self.rows if r['split']=='train' and self.byid[r['region']]['use_for_training']];expected={s['id'] for s in self.specs if s['use_for_training'] and s['audit_status']!='quarantined'}
  with np.load(ROOT/'model/references.npz',allow_pickle=False) as b,np.load(ROOT/'real_data/features.npz',allow_pickle=False) as x:
   n=int(b['original_reference_count']);self.assertEqual(set(b['real_region_ids']),expected);self.assertEqual(len(expected),self.api.report['real_train_regions']);self.assertEqual(len(train),self.api.report['real_train_windows']);self.assertNotIn('18118',set(b['real_source_parts']));self.assertEqual(list(x['files']),[r['file'] for r in self.rows]);np.testing.assert_array_equal(b['features'][n:],x['features'][[r['split']=='train' for r in self.rows]].astype(np.float16));self.assertEqual(list(b['labels'][n:]),[self.api.names.index(r['class_id']) for r in train]);self.assertEqual(list(b['entry_ids'][n:]),[r['entry_id'] for r in train])
 def test_known_legend_prefix_and_weights_are_preserved(self):
  history=ROOT/'history'
  original=json.loads((history/'known_legend_prefix.json').read_text())
  with np.load(ROOT/'model/references.npz',allow_pickle=False) as b:
   n=int(b['original_reference_count']);self.assertEqual(n,7360)
   for k,h in original['sha256'].items():self.assertEqual(hashlib.sha256(b[k][:n].tobytes()).hexdigest(),h)
  lock=json.loads((ROOT/'training/silty/selection_lock.json').read_text());self.assertEqual(sha(ROOT/'model/weights.pt'),lock['checkpoint_sha256']);self.assertTrue(self.api.report['head_parameters_changed']);self.assertTrue(json.loads((ROOT/'training/silty/encoder_proof.json').read_text())['encoder_parameters_exactly_equal'])
 def test_preparation_and_runtime_match_for_every_active_region(self):
  for s in self.specs:
   if s['audit_status']=='quarantined':continue
   def capture(patches,boxes,*args):return dict(boxes=[list(b) for b in boxes],hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in patches])
   with patch.object(self.api,'_predict',side_effect=capture):result=self.api.predict_on_sheet(Image.open(ROOT/s['image']).convert('RGB'),s['bbox'],Image.open(ROOT/s['mask']),'%s'%s['legend_part'])
   rows=[r for r in self.rows if r['region']==s['id']];self.assertEqual(result['boxes'],[json.loads(r['bbox']) for r in rows],s['id']);self.assertEqual(result['hashes'],[r['sha256'] for r in rows],s['id'])
 def test_corrected_basalt_has_no_stale_real_support(self):
  s=self.byid['D023_17363_p008'];self.assertEqual(s['entry_id'],'F17363_01_v3');old=s['audit_original']['class_id'];self.assertNotEqual(old,s['class_id']);self.assertEqual(self.api.classes[old]['origin'],'legend_only');self.assertEqual(self.api.classes[s['class_id']]['origin'],'real_regions')
 def test_dataset_binding_and_features_meta_are_current(self):
  for file in ['model/dataset_binding.json','real_data/features_meta.json']:
   binding=json.loads((ROOT/file).read_text())
   for p,h in binding['files_sha256'].items():self.assertEqual(sha(ROOT/p),h,p)
  self.assertEqual(len(self.rows),sum(json.loads((ROOT/'real_data/summary.json').read_text())['windows_by_split'].values()))
 def test_crosswalk_joins_entries_without_merging_output_rows(self):
  with (ROOT/'catalog_crosswalk_64_82.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
  self.assertEqual(len(rows),230);self.assertEqual(len({r['old64_class_id'] for r in rows}),64);self.assertEqual(len({r['new82_class_id'] for r in rows}),82);self.assertEqual({r['new82_entry_id'] for r in rows},{e['entry_id'] for e in self.api.catalog['entries']})
 def test_ready_crop_uses_same_stable_extractor(self):
  from PIL import ImageDraw
  image=Image.new('RGB',(800,80),'white');draw=ImageDraw.Draw(image)
  for x in range(10,790,23):draw.line((x,30,x+12,30),fill='black',width=2)
  mask=Image.new('L',image.size,255);ImageDraw.Draw(mask).rectangle((130,0,180,25),fill=0)
  def capture(patches,boxes,*args):return dict(boxes=[list(b) for b in boxes],hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in patches])
  with patch.object(self.api,'_predict',side_effect=capture):
   crop=self.api.predict_crop(image,'2',mask);sheet=self.api.predict_on_sheet(image,[240,30,288,40],mask,'2')
  self.assertEqual(crop['boxes'],sheet['boxes']);self.assertEqual(crop['hashes'],sheet['hashes'])
if __name__=='__main__':unittest.main()
