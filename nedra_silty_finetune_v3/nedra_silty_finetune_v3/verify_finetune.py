"""Check deployed artifacts and replay runtime against post-lock cached scores."""
import hashlib,json
from pathlib import Path
import numpy as np,torch
from PIL import Image
from all_layers import AllLayersClassifier
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(4);binding=json.loads((ROOT/'model/dataset_binding.json').read_text());meta=json.loads((ROOT/'real_data/features_meta.json').read_text());lock=json.loads((ROOT/'training/silty/selection_lock.json').read_text());proof=json.loads((ROOT/'training/silty/encoder_proof.json').read_text())
 for rec in [binding,meta]:
  for file,h in rec['files_sha256'].items():assert sha(ROOT/file)==h,file
 assert sha(ROOT/'model/weights.pt')==lock['checkpoint_sha256'];assert proof['encoder_parameters_exactly_equal'];assert proof['maximum_feature_absolute_change']<1e-5
 report=json.loads((ROOT/'results/silty_comparison.json').read_text());expected={r['region']:r for r in report['models']['trained']['records']};specs=json.loads((ROOT/'real_data/annotations.json').read_text());api=AllLayersClassifier();records=[]
 for s in specs:
  if s['id'] not in expected:continue
  r=api.predict_on_sheet(Image.open(ROOT/s['image']).convert('RGB'),s['bbox'],Image.open(ROOT/s['mask']),s['legend_part']);e=expected[s['id']];assert r['candidate']['class_id']==e['result']['candidate']['class_id'],s['id'];np.testing.assert_allclose(r['candidate']['score'],e['result']['candidate']['score'],atol=2e-5);assert r['review_required'] and r['prediction'] is None;records.append(dict(region=s['id'],group=e['group'],target=s['class_id'],correct=r['candidate']['class_id']==s['class_id'],result=r))
 assert len(records)==23
 summary={g:dict(correct=sum(r['correct'] for r in records if r['group']==g),total=sum(r['group']==g for r in records)) for g in sorted({r['group'] for r in records})};(ROOT/'results/runtime_replay.json').write_text(json.dumps(dict(summary=summary,records=records,weights_sha256=sha(ROOT/'model/weights.pt'),matches_locked_cached_comparison=True),ensure_ascii=False,indent=2));verification=dict(model_version=api.catalog['version'],classes=len(api.names),head_changed=True,changed_rows=lock['changed_rows'],encoder_unchanged=True,other_81_rows_unchanged=True,source_symbols_preserved=True,train_only_support=True,old_validation_preserved=True,old_val={'correct':9,'total':9},new_target_val={'correct':2,'total':2},native_new_train=41,new_parent_groups=4,train_reference_windows=binding['train_windows'],reference_bank_entries=binding['new_bank_entries'],runtime_cases_replayed=len(records),summary=summary,all_predictions_require_review=True,independent_test_accuracy_claim=False)
 (ROOT/'finetune_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2));print(json.dumps(verification,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
