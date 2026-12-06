"""Optionally recover the exact native source pages used by annotate_real.py from supplied PDFs."""
import argparse,hashlib,json
from pathlib import Path
import fitz
from PIL import Image
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pdf-dir',required=True,type=Path);p.add_argument('--output-dir',type=Path,default=ROOT.parent/'tmp/real_regions');a=p.parse_args()
    specs=json.loads((ROOT/'real_data/annotations.json').read_text());pages={}
    for s in specs:pages[(s['legend_part'],s['source_page'])]=s['source_image_sha256']
    (a.output_dir/'pages').mkdir(parents=True,exist_ok=True);(a.output_dir/'previews').mkdir(exist_ok=True)
    for source in sorted({key[0] for key in pages}):
        name='Папка 3.pdf' if source=='3' else source+'.pdf';path=a.pdf_dir/name
        with fitz.open(path) as doc:
            for (part,pn),digest in pages.items():
                if part!=source:continue
                image=max(doc[pn-1].get_images(full=True),key=lambda x:x[2]*x[3]);data=doc.extract_image(image[0]);assert hashlib.sha256(data['image']).hexdigest()==digest,(source,pn,'Source differs')
                out=a.output_dir/'pages'/f'{source}_p{pn:03}.{data["ext"]}';out.write_bytes(data['image']);im=Image.open(out).convert('RGB');im.thumbnail((1800,1300));im.save(a.output_dir/'previews'/f'{source}_p{pn:03}.jpg',quality=90)
                print(source,pn,'verified',flush=True)
if __name__=='__main__':main()
