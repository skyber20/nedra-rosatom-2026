"""Class-agnostic, native-pixel frames fixed to the supplied image grid.

Mask edits whiten unsupported pixels but never shrink, recenter or resize a
frame. The caller supplies ONLY the seeded connected component. All returned
coordinates are half-open pixels in the input image.
"""
from dataclasses import dataclass
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

@dataclass(frozen=True)
class WindowConfig:
 width:int=192
 height:int=96
 stride_fraction:float=.5
 min_coverage:float=.15
 min_support_pixels:int=480
 min_supported_rows:int=10
 min_ink_pixels:int=8
 max_windows:int=96
 def __post_init__(self):
  if self.width!=192 or self.height!=96:raise ValueError('This model uses native 192x96 frames')
  if self.stride_fraction not in (1/6,.25,1/3,.5,1.):raise ValueError('Unsupported native-grid stride fraction')
  if not 0<self.min_coverage<=1:raise ValueError('Invalid mask coverage')
  if min(self.min_support_pixels,self.min_supported_rows,self.min_ink_pixels,self.max_windows)<1:raise ValueError('Positive thresholds required')

def starts(length,size,stride):
 if length<=size:return [0]
 positions=list(range(0,length-size+1,stride));last=length-size
 # Avoid near-duplicate frames one pixel apart at a clipped edge.
 if last!=positions[-1]:
  if len(positions)>1 and last-positions[-1]<stride/2:positions[-1]=last
  else:positions.append(last)
 return positions

def extract_windows(sheet,component_mask,config=None):
 cfg=config or WindowConfig();sheet=sheet.convert('RGB')
 if component_mask.size!=sheet.size:raise ValueError('Image and mask dimensions differ')
 w,h=sheet.size
 if w<48 or h<20:return []
 valid=np.asarray(component_mask.convert('L'))>=128;pixels=np.asarray(sheet).copy();pixels[~valid]=255
 ww,hh=min(w,cfg.width),min(h,cfg.height);sx=max(1,round(cfg.width*cfg.stride_fraction));sy=max(1,round(cfg.height*cfg.stride_fraction));boxes=[]
 for y in starts(h,hh,sy):
  for x in starts(w,ww,sx):
   support=valid[y:y+hh,x:x+ww]
   if support.sum()<cfg.min_support_pixels or support.mean()<cfg.min_coverage or (support.any(1)).sum()<cfg.min_supported_rows:continue
   crop=pixels[y:y+hh,x:x+ww]
   if (crop.min(2)<180).sum()<cfg.min_ink_pixels:continue
   boxes.append((x,y,x+ww,y+hh))
 if len(boxes)>cfg.max_windows:boxes=[boxes[i] for i in np.linspace(0,len(boxes)-1,cfg.max_windows).round().astype(int)]
 out=[]
 for x,y,r,b in boxes:
  # Allocate at most max_windows canvases, including on a full native sheet.
  patch=Image.new('RGB',(192,192),'white');patch.paste(Image.fromarray(pixels[y:b,x:r]),((192-ww)//2,(192-hh)//2));out.append((patch,(x,y,r,b)))
 return out

def load_config(root=None):
 root=Path(root) if root else Path(__file__).resolve().parent;p=root/'window_config.json'
 if not p.exists():raise ValueError('A locked window_config.json is required for runtime')
 return WindowConfig(**json.loads(p.read_text())['parameters'])

def image_windows(sheet,mask,spec=None):
 return extract_windows(sheet,mask,load_config())
