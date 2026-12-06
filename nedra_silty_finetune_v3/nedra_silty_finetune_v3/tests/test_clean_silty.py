"""Clean-source supervision, frozen-encoder training and leakage invariants."""
import csv,hashlib,json,unittest
from pathlib import Path
import numpy as np,torch
from PIL import Image
from ultralytics import YOLO
from all_layers import ROOT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class CleanSiltyTests(unittest.TestCase):
 def test_locked_new_labels_and_disjoint_sources(self):
  lock=json.loads((ROOT/'new_data/label_lock.json').read_text());self.assertEqual(sha(ROOT/'new_data/annotations.json'),lock['annotations_sha256']);self.assertEqual(sha(ROOT/'new_data/parents.json'),lock['parents_sha256']);rows=json.loads((ROOT/'new_data/annotations.json').read_text());train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val'];self.assertEqual(len(train),41);self.assertEqual(len(val),2);self.assertEqual(len({r['parent_group'] for r in train}),4);self.assertTrue({(r['legend_part'],r['source_page']) for r in train}.isdisjoint({(r['legend_part'],r['source_page']) for r in val}));self.assertFalse(any(r['legend_part']=='18118' for r in train))
 def test_new_crops_reconstruct_from_reviewed_native_parents(self):
  parents={r['parent_id']:r for r in json.loads((ROOT/'new_data/parents.json').read_text())};rows=json.loads((ROOT/'new_data/annotations.json').read_text());catalog=json.loads((ROOT/'model/catalog.json').read_text());es={e['entry_id']:e for e in catalog['entries']}
  for r in rows:
   self.assertEqual(sha(ROOT/r['image']),r['image_sha256']);self.assertEqual(sha(ROOT/r['mask']),r['mask_sha256']);parent=parents[r['review_parent']];pl,pt,pr,pb=parent['source_bbox'];l,t,rr,b=r['source_bbox'];expected=Image.open(ROOT/parent['file']).convert('RGB').crop((l-pl,t-pt,rr-pl,b-pt));np.testing.assert_array_equal(np.asarray(expected),np.asarray(Image.open(ROOT/r['image']).convert('RGB')));self.assertEqual(es[r['entry_id']]['class_id'],r['class_id']);self.assertEqual(es[r['entry_id']]['legend_part'],r['legend_part']);mask=np.asarray(Image.open(ROOT/r['mask']));self.assertLessEqual(set(np.unique(mask)),{0,255});x,y,xx,yy=r['bbox'];self.assertTrue((mask[y:yy,x:xx]==255).all());self.assertEqual(r['use_for_training'],r['split']=='train')
 def test_augmentations_are_train_only_and_parent_grouped(self):
  rows={r['id']:r for r in json.loads((ROOT/'new_data/annotations.json').read_text())};aug=json.loads((ROOT/'new_data/training_augmentations.json').read_text());self.assertEqual(len(aug),82)
  for a in aug:
   self.assertEqual(rows[a['region']]['split'],'train');self.assertEqual(rows[a['region']]['parent_group'],a['parent_group']);self.assertTrue((ROOT/a['file']).is_file());self.assertIn(a['scale'],[.75,.9])
 def test_head_changed_but_encoder_and_other_rows_are_identical(self):
  torch.set_num_threads(4);a=YOLO(ROOT/'training/source_weights.pt').model.float();b=YOLO(ROOT/'model/weights.pt').model.float();lock=json.loads((ROOT/'training/silty/selection_lock.json').read_text());keys=list(a.names.values());changed=[]
  for k,v in a.state_dict().items():
   if '.linear.' not in k:self.assertTrue(torch.equal(v,b.state_dict()[k]),k)
  for i,key in enumerate(keys):
   if not torch.equal(a.model[-1].linear.weight[i],b.model[-1].linear.weight[i]) or not torch.equal(a.model[-1].linear.bias[i],b.model[-1].linear.bias[i]):changed.append(key)
  self.assertEqual(changed,lock['changed_rows']);self.assertEqual(changed,['rock_c111f43faa']);self.assertEqual(sha(ROOT/'model/weights.pt'),lock['checkpoint_sha256'])
 def test_all_window_splits_and_old_validation_are_protected(self):
  with (ROOT/'real_data/manifest.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
  seen={}
  for r in rows:self.assertEqual(seen.setdefault(r['sha256'],r['split']),r['split'])
  run=json.loads((ROOT/'training/silty/training.json').read_text());v=run['best']['validation'];self.assertEqual(v['old_correct'],9);self.assertEqual(v['new_correct'],2);self.assertEqual(v['known_symbol_regressions'],[]);self.assertTrue(json.loads((ROOT/'training/silty/selection_lock.json').read_text())['selected_without_test_scores'])
if __name__=='__main__':unittest.main()
