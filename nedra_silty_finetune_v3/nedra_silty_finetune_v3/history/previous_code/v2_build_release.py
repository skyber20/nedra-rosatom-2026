"""Build portable full/runtime distributions; omit regenerable feature cache."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT.parent/'deliverables_real_diverse'

RUNTIME_ROOT={'all_layers.py','model_layers.py','requirements.txt','README.md','REPORT.md','class_catalog.csv','ENVIRONMENT.json'}
RUNTIME_ROOT.update({'README_ALL_CLASSES_PREVIOUS.md','REPORT_ALL_CLASSES_PREVIOUS.md','DATASET_README.md'})
BASE_FILES={'predict_layer.py','windows.py','model_layers.py','requirements.txt'}
def select(path,runtime=False):
    rel=path.relative_to(ROOT);s=rel.as_posix()
    if '__pycache__' in rel.parts or any(p.startswith('.') for p in rel.parts) or path.suffix=='.pyc':return False
    if s=='SHA256SUMS.json' or s=='training/features.npz':return False
    if len(rel.parts)>1 and rel.parts[0]=='baseline_v4' and rel.parts[1] in {'previous_model','training_matched'}:return False
    if len(rel.parts)>1 and rel.parts[0]=='dataset' and rel.parts[1] in {'train','synthetic_val','synthetic_test'}:return False
    if not runtime:return True
    if len(rel.parts)==1:return s in RUNTIME_ROOT
    if rel.parts[0]=='model' and rel.name.startswith('previous_'):return False
    if rel.parts[0] in {'model','examples','results'}:return True
    if rel.parts[0]=='real_data' and (len(rel.parts)==2 and path.suffix in {'.json','.csv','.jpg','.md'} or rel.parts[1]=='regions'):return True
    if s=='training/report.json':return True
    if rel.parts[0]=='baseline_v4':
        child=rel.parts[1]
        if child in {'model','lithology','contextual'}:return True
        if len(rel.parts)==2 and child in BASE_FILES:return True
        if child=='regions' and rel.name in {'weather_18118.png','weather_18118_mask.png'}:return True
    return False

def build(runtime):
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and select(p,runtime))
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    name='nedra_v4_real_diverse_'+('runtime' if runtime else 'full')+'.zip';target=OUTPUT/name
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,ROOT.name+'/'+p.relative_to(ROOT).as_posix())
        z.writestr(ROOT.name+'/SHA256SUMS.json',json.dumps(hashes,indent=2))
    # Validate CRC and exact bytes of every delivered member.
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for path,expected in hashes.items():assert hashlib.sha256(z.read(ROOT.name+'/'+path)).hexdigest()==expected,path
    return dict(name=name,path=str(target),bytes=target.stat().st_size,md5=hashlib.md5(target.read_bytes()).hexdigest(),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),files=len(files),runtime=runtime)

def main():
    OUTPUT.mkdir(exist_ok=True);records=[build(False),build(True)]
    files=sorted(p for p in (ROOT/'real_data').rglob('*') if p.is_file())+[ROOT/'class_catalog.csv',ROOT/'model/catalog.json',ROOT/'DATASET_README.md']
    path=OUTPUT/'nedra_real_diverse_dataset.zip'
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,ROOT.name+'/'+p.relative_to(ROOT).as_posix())
        z.writestr(ROOT.name+'/SHA256SUMS.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for f,digest in hashes.items():assert hashlib.sha256(z.read(ROOT.name+'/'+f)).hexdigest()==digest
    records.append(dict(name=path.name,path=str(path),bytes=path.stat().st_size,md5=hashlib.md5(path.read_bytes()).hexdigest(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),files=len(files),dataset_only=True))
    (OUTPUT/'release_manifest.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))
if __name__=='__main__':main()
