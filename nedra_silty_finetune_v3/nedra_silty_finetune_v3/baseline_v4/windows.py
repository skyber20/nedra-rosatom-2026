"""Use identical mask-aware context and normalization for training and live inference."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

from contextual import ContextConfig,prepare_context
from lithology.selective import extract_patches

CONTEXT_SIZE=(512,192)


def contexts(sheet,mask,spec):
    config=ContextConfig(target_size=CONTEXT_SIZE)
    if spec["split"]=="regression":
        prepared=prepare_context(sheet,spec["bbox"],mask,config)
        return [prepared] if prepared.ready else []
    width,height=sheet.size
    valid=np.asarray(mask.convert("L"))>=128
    seeds=[]
    # Enumerate support along each column band so a thin layer cannot fall between vertical grid rows.
    for x in range(0,width-47,96):
        support=valid[:,x:x+48].mean(axis=1)>=.8
        runs=np.flatnonzero(np.diff(np.r_[False,support,False])).reshape(-1,2)
        for top,bottom in runs:
            if bottom-top<10:
                continue
            starts=sorted({*range(int(top),int(bottom)-9,48),
                           int((top+bottom-10)//2),int(bottom)-10})
            for y in starts:
                if valid[y:y+10,x:x+48].mean()>=.8:
                    seeds.append([x,y,x+48,y+10])
    if len(seeds)>128:
        indices=np.linspace(0,len(seeds)-1,128).round().astype(int)
        seeds=[seeds[i] for i in indices]
    output={}
    for seed in seeds:
        p=prepare_context(sheet,seed,mask,config)
        if p.ready:
            key=tuple(p.metadata["context_bbox"])
            output.setdefault(key,p)
    return list(output.values())


def image_windows(sheet,mask,spec):
    found={}
    for prepared in contexts(sheet,mask,spec):
        patches,boxes,_=extract_patches(prepared.image,prepared.mask)
        left,top,_,_=prepared.metadata["context_bbox"]
        for patch,box in zip(patches,boxes):
            coords=(left+box[0],top+box[1],left+box[2],top+box[3])
            digest=hashlib.sha256(patch.tobytes()).hexdigest()
            found.setdefault((coords,digest),(patch,coords))
    windows=list(found.values())
    if len(windows)>96:
        indices=np.linspace(0,len(windows)-1,96).round().astype(int)
        windows=[windows[i] for i in indices]
    return windows


def region_windows(root,spec):
    with Image.open(Path(root)/spec["image"]) as sheet,Image.open(Path(root)/spec["mask"]) as mask:
        return image_windows(sheet,mask,spec)
