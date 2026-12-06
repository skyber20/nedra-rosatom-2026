"""Activate the locked head, re-extract frozen features, rebuild TRAIN support."""
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'baseline_v4'))
from ultralytics import YOLO
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(4);out=ROOT/'training/silty';lock=json.loads((out/'selection_lock.json').read_text());source=ROOT/'training/source_weights.pt';selected=out/'selected_head.pt';assert sha(selected)==lock['checkpoint_sha256'];assert lock['head_changed'] and lock['arm']!='previous'
 old=YOLO(source).model.float();new=YOLO(selected).model.float();oldstate=old.state_dict();newstate=new.state_dict();changed=[]
 for k,a in oldstate.items():
  if not torch.equal(a,newstate[k]):changed.append(k)
 assert set(changed)<={'model.10.linear.weight','model.10.linear.bias'};assert changed
 with np.load(ROOT/'real_data/features.npz',allow_pickle=False) as z:before=z['features'].copy();files=z['files'].copy()
 shutil.copy2(selected,ROOT/'model/weights.pt')
 import prepare_real
 prepare_real.main()
 with np.load(ROOT/'real_data/features.npz',allow_pickle=False) as z:
  assert np.array_equal(files,z['files']);delta=float(np.max(abs(before-z['features'])));assert delta<1e-5;after_sha=hashlib.sha256(z['features'].tobytes()).hexdigest()
 proof=dict(source_weights_sha256=sha(source),new_weights_sha256=sha(selected),changed_parameters=changed,encoder_parameters_exactly_equal=True,old_feature_array_sha256=hashlib.sha256(before.tobytes()).hexdigest(),new_feature_array_sha256=after_sha,maximum_feature_absolute_change=delta,feature_rows=len(before));(out/'encoder_proof.json').write_text(json.dumps(proof,indent=2))
 import refresh_silty_support
 refresh_silty_support.main()
 import freeze_field_plan
 freeze_field_plan.main()
 print('DEPLOYED',lock['arm'],lock['step'],sha(ROOT/'model/weights.pt'),flush=True)
if __name__=='__main__':main()
