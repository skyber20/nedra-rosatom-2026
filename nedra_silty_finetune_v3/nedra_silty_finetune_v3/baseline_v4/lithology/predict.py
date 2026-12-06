"""Public API for selective layer classification."""
import argparse
import json
from pathlib import Path
from PIL import Image
from .selective import LayerClassifier, classify_layer, extract_patches

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--weights',type=Path);p.add_argument('--mask',type=Path)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Choose a new output file')
    import torch
    torch.set_num_threads(4)
    classifier=LayerClassifier(weights=a.weights)
    with Image.open(a.image) as image:
        if a.mask:
            with Image.open(a.mask) as mask:result=classifier.predict(image,mask)
        else:result=classifier.predict(image)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','prediction','candidate','review_reasons']},ensure_ascii=False))
