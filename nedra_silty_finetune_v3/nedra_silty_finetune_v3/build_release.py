"""Build the complete portable v3 release, excluding interpreter caches."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parent

def main():
    files=sorted(p for p in ROOT.rglob('*') if p.is_file()
                 and '__pycache__' not in p.parts and p.suffix not in {'.pyc','.zip'}
                 and p.name not in {'SHA256SUMS.json','connection_prepare.log'})
    sums={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=ROOT/'SHA256SUMS.json'
    manifest.write_text(json.dumps(sums,ensure_ascii=False,indent=2),encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'nedra_silty_finetune_v3.zip')
    output=parser.parse_args().output.resolve()
    with ZipFile(output,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,manifest]:z.write(p,'nedra_silty_finetune_v3/'+str(p.relative_to(ROOT)))
    with ZipFile(output) as z:assert z.testzip() is None
    print(json.dumps(dict(file=str(output),size=output.stat().st_size,
                         sha256=hashlib.sha256(output.read_bytes()).hexdigest(),files=len(files)+1),indent=2))
if __name__=='__main__':main()
