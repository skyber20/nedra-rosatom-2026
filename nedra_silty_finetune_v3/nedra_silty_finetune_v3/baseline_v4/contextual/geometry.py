"""Select native-pixel context from the seeded mask component, without a model.

All coordinates are sheet-relative, half-open integer pixels. The selected frame
retains every supported seed pixel; unsupported ROI margins may be trimmed. Pixels outside the selected layer component are whitened.
"""
from dataclasses import dataclass
from numbers import Integral
import math
import cv2
import numpy as np
from PIL import Image,ImageDraw

@dataclass(frozen=True)
class ContextConfig:
    target_size: tuple[int,int] = (192,96)
    min_coverage: float = .90
    min_seed_coverage: float = .50
    min_component_share: float = .80
    boundary_margin: int = 1
    width_step: int = 8
    height_step: int = 4
    def __post_init__(self):
        if len(self.target_size)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) or v<1 or v>4096 for v in self.target_size):
            raise ValueError('target_size must contain two integer dimensions in 1..4096')
        for name in ['min_coverage','min_seed_coverage','min_component_share']:
            value=getattr(self,name)
            if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<=1:raise ValueError(f'{name} must be in (0,1]')
        for name in ['boundary_margin','width_step','height_step']:
            v=getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Integral) or v<(0 if name=='boundary_margin' else 1):raise ValueError(f'Invalid {name}')
        if self.boundary_margin>32:raise ValueError('boundary_margin is limited to 32 pixels')

@dataclass
class PreparedContext:
    metadata: dict
    image: Image.Image | None = None
    mask: Image.Image | None = None
    @property
    def ready(self):return self.image is not None

def validate_bbox(bbox,size):
    if not isinstance(bbox,(list,tuple)) or len(bbox)!=4 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in bbox):
        raise ValueError('bbox must be four integer pixels [left, top, right, bottom)')
    l,t,r,b=map(int,bbox);w,h=size
    if not 0<=l<r<=w or not 0<=t<b<=h:raise ValueError('bbox is outside the supplied sheet')
    return l,t,r,b

def _mask_crop(mask,box,size):
    if isinstance(mask,Image.Image):
        if mask.size!=size:raise ValueError('Mask must have the SAME dimensions and coordinate frame as the sheet; it is never resized')
        values=np.asarray(mask.crop(box).convert('L'))
    else:
        a=np.asarray(mask)
        if a.ndim!=2 or a.shape!=(size[1],size[0]):raise ValueError('Array mask must have sheet shape (height,width)')
        if a.dtype==np.bool_:return a[box[1]:box[3],box[0]:box[2]].copy()
        if not np.issubdtype(a.dtype,np.number):raise ValueError('Unsupported mask dtype')
        values=a[box[1]:box[3],box[0]:box[2]]
    if not np.isfinite(values).all():raise ValueError('Mask contains non-finite values')
    if values.size and (values.min()<0 or values.max()>255):raise ValueError('Mask values must be in 0..255, or floating probabilities in 0..1')
    if values.size and values.max()<=1:return values>=.5
    return values>=128

def polygon_mask(size,polygon,holes=()):
    """Integer pixel vertices; filled edges included by Pillow, holes are black."""
    def points(vertices):
        if not isinstance(vertices,(list,tuple)) or len(vertices)<3:raise ValueError('A polygon needs at least 3 vertices')
        out=[]
        for pair in vertices:
            if len(pair)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in pair):raise ValueError('Polygon vertices must be integer sheet pixels')
            x,y=map(int,pair)
            if not 0<=x<size[0] or not 0<=y<size[1]:raise ValueError('Polygon vertex outside sheet')
            out.append((x,y))
        area=sum(out[i][0]*out[(i+1)%len(out)][1]-out[(i+1)%len(out)][0]*out[i][1] for i in range(len(out)))
        if area==0:raise ValueError('Degenerate polygon')
        return out
    image=Image.new('L',size,0);draw=ImageDraw.Draw(image);draw.polygon(points(polygon),fill=255)
    for hole in holes:draw.polygon(points(hole),fill=0)
    return image

def rectangle_mask(size,bbox):
    """Diagnostic support only; this does not establish a geological boundary."""
    l,t,r,b=validate_bbox(bbox,size);mask=Image.new('L',size,0);ImageDraw.Draw(mask).rectangle((l,t,r-1,b-1),fill=255);return mask

def _sizes(minimum,maximum,step,extent):
    return sorted({minimum,maximum,min(maximum,max(minimum,extent)),*range(minimum,maximum+1,step)},reverse=True)

def prepare_context(sheet,bbox,layer_mask,config=None,*,mask_source='provided'):
    config=config or ContextConfig();bbox=validate_bbox(bbox,sheet.size);l,t,r,b=bbox;sw,sh=sheet.size
    metadata=dict(status='blocked',input_bbox=list(bbox),context_bbox=None,target_size=list(config.target_size),mask_source=mask_source,mask_frame='sheet',boundary_margin=config.boundary_margin,min_coverage=config.min_coverage,selection='Maximum supported native pixels, then coverage, then area, then distance from supported seed center; every supported seed pixel retained; no model scores or classes used',review_reasons=[])
    def blocked(reason):metadata['review_reasons']=[reason];return PreparedContext(metadata)
    if layer_mask is None:return blocked('layer_mask_required_for_context')
    # Enough margin to observe every frame that can contain the seed ROI.
    mx,my=config.target_size[0]+config.boundary_margin+1,config.target_size[1]+config.boundary_margin+1
    search=(max(0,l-mx),max(0,t-my),min(sw,r+mx),min(sh,b+my));sl,st,sr,sb=search
    valid=_mask_crop(layer_mask,search,sheet.size)
    if config.boundary_margin:
        radius=config.boundary_margin;kernel=np.ones((2*radius+1,2*radius+1),np.uint8)
        valid=cv2.erode(valid.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    _,labels,stats,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8),8)
    rl,rt,rr,rb=l-sl,t-st,r-sl,b-st;seed=labels[rt:rb,rl:rr]
    votes=np.bincount(seed.ravel(),minlength=len(stats));votes[0]=0;seed_valid=int(votes.sum());seed_area=(r-l)*(b-t)
    metadata.update(search_bbox=list(search),seed_supported_pixels=seed_valid,seed_coverage=seed_valid/seed_area)
    if seed_valid==0:return blocked('no_layer_pixels_in_seed')
    if seed_valid/seed_area<config.min_seed_coverage:return blocked('insufficient_layer_support_in_seed')
    component=int(votes.argmax());share=float(votes[component]/seed_valid);metadata['seed_component_share']=share
    if share<config.min_component_share:return blocked('ambiguous_disconnected_mask_components')
    support=labels==component;component_seed=int(votes[component]);metadata['seed_supported_pixels']=component_seed;metadata['seed_component_coverage']=component_seed/seed_area
    if component_seed/seed_area<config.min_seed_coverage:return blocked('insufficient_selected_component_in_seed')
    seed_y,seed_x=np.where(seed==component)
    al,at,ar,ab=rl+int(seed_x.min()),rt+int(seed_y.min()),rl+int(seed_x.max())+1,rt+int(seed_y.max())+1
    metadata['supported_seed_bbox']=[sl+al,st+at,sl+ar,st+ab]
    x,y,cw,ch,_=map(int,stats[component]);max_w=min(max(ar-al,config.target_size[0]),sr-sl);max_h=min(max(ab-at,config.target_size[1]),sb-st)
    widths=_sizes(ar-al,max_w,config.width_step,cw);heights=_sizes(ab-at,max_h,config.height_step,ch)
    sizes=sorted(((w,h) for w in widths for h in heights),key=lambda p:p[0]*p[1],reverse=True)
    integral=np.pad(support,((1,0),(1,0))).cumsum(0,dtype=np.int64).cumsum(1,dtype=np.int64)
    center_x,center_y=(al+ar)/2,(at+ab)/2;best=None;best_score=None
    for w,h in sizes:
        area=w*h
        if best_score is not None and area<best_score[0]:continue
        xmin,xmax=max(0,ar-w),min(al,sr-sl-w);ymin,ymax=max(0,ab-h),min(at,sb-st-h)
        if xmin>xmax or ymin>ymax:continue
        xs=np.arange(xmin,xmax+1);ys=np.arange(ymin,ymax+1)
        counts=integral[(ys+h)[:,None],(xs+w)[None,:]]-integral[ys[:,None],(xs+w)[None,:]]-integral[(ys+h)[:,None],xs[None,:]]+integral[ys[:,None],xs[None,:]]
        eligible=counts>=math.ceil(area*config.min_coverage-1e-9)
        if not eligible.any():continue
        maximum=int(counts[eligible].max());positions=np.argwhere(eligible & (counts==maximum))
        distances=(xs[positions[:,1]]+w/2-center_x)**2+(ys[positions[:,0]]+h/2-center_y)**2
        pick=int(np.argmin(distances));iy,ix=map(int,positions[pick]);px,py=int(xs[ix]),int(ys[iy]);score=(maximum,maximum/area,area,-float(distances[pick]),-py,-px)
        if best_score is None or score>best_score:best_score=score;best=(px,py,w,h)
    if best is None:return blocked('no_context_frame_with_required_mask_coverage')
    x,y,w,h=best;selected=support[y:y+h,x:x+w];context_bbox=(sl+x,st+y,sl+x+w,st+y+h)
    # No interpolation and no neighboring-rock pixels enter the model.
    image=np.asarray(sheet.crop(context_bbox).convert('RGB')).copy();image[~selected]=255
    mask=Image.fromarray((selected*255).astype(np.uint8));supported=int(selected.sum())
    metadata.update(status='expanded' if supported>component_seed else 'unchanged',context_bbox=list(context_bbox),actual_size=[w,h],supported_pixels=supported,coverage=supported/(w*h),added_supported_pixels=supported-component_seed,seed_component_share=share,masked_pixels=w*h-supported)
    assert context_bbox[0]<=sl+al and context_bbox[1]<=st+at and context_bbox[2]>=sl+ar and context_bbox[3]>=st+ab
    return PreparedContext(metadata,Image.fromarray(image),mask)
