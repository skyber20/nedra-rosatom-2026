"""Prepare a wide, annotated view and a clean native crop for a single lithology decision."""

from math import ceil, floor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments.well_contacts.extract import axis_x
from .interval_crops import contact_y
from .records import sha256

INK = "#ab19bd"


def _connected_band(part, well_id, interval, tracks, xs):
    """Keep actual samples connected to both endpoints, up to each neighbouring shaft's midpoint."""
    a, b = part["source_bbox_px"][:2]
    endpoints = [interval[key] for key in ("top", "bottom")]
    (xt, yt), (xb, yb) = [p["source_px"] for p in endpoints]
    valid = np.ones(len(xs), dtype=bool)
    curves = []
    for p in endpoints:
        idx = p.get("track")
        if not isinstance(idx, int) or not 0 <= idx < len(tracks) or len(tracks[idx]) < 2:
            return None
        tx = tracks[idx][:, 0] + a
        yy, ok = contact_y({"source_px": p["source_px"], "track": idx}, xs, tracks, (a, b))
        valid &= ok & (xs >= tx[0]) & (xs <= tx[-1])
        curves.append(yy)
    valid &= curves[1] > curves[0]
    target_x = np.array([xt, (xt+xb)/2, xb])
    for key, other in part.get("sampling_axes", ()):
        if key == well_id:
            continue
        py = np.array([yt, (yt+yb)/2, yb]) - b
        if py.min() > other.get("bottom", float("inf")) or py.max() < other.get("top", -float("inf")):
            continue
        other_x = a + axis_x(other, py)
        if np.all(other_x < target_x):
            valid &= xs > np.max((other_x + target_x)/2)
        elif np.all(other_x > target_x):
            valid &= xs < np.min((other_x + target_x)/2)
        else:
            return None
    i, j = sorted((round(xt)-xs[0], round(xb)-xs[0]))
    if not (0 <= i <= j < len(xs)) or not valid[i:j+1].all():
        return None
    gaps = np.flatnonzero(~valid)
    start = int(gaps[gaps<i][-1]+1) if (gaps<i).any() else 0
    stop = int(gaps[gaps>j][0]) if (gaps>j).any() else len(xs)
    return xs[start:stop], curves[0][start:stop], curves[1][start:stop]


def _mark_count(tile):
    rgb = np.asarray(tile)
    ink = ((rgb.max(2)<165) & (np.ptp(rgb, axis=2)<55)).astype("uint8")
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h, area = stats[1:].T
    # Only complete dark marks count. The border, the shaft and long technical lines provide no proof.
    return int(np.count_nonzero((area>=3) & (x>0) & (y>0) & (x+w<tile.width) & (y+h<tile.height)
                                & (w<=80) & (h<=65) & ((h<=3*w) | (w>=4))))


def _native_details(image, part, interval, band):
    if band is None:
        return []
    xs, roof, base = band
    a,b,c,d = part["source_bbox_px"]
    ox,oy = part["image_origin_px"]
    xt, xb = [interval[k]["source_px"][0] for k in ("top","bottom")]
    chosen = []
    for side in (-1, 1):
        flank = np.flatnonzero(xs < min(xt,xb)-13 if side < 0 else xs > max(xt,xb)+13)
        if flank.size < 18:
            continue
        best = None
        for width in dict.fromkeys((min(105, len(flank)), min(48, len(flank)))):
            starts = set(range(int(flank[0]), int(flank[-1])-width+2, 30))
            starts.add(int(flank[-1])-width+1)
            for start in sorted(starts):
                end = start+width
                y0 = max(b, ceil(float(roof[start:end].max())+1))
                y1 = min(d, floor(float(base[start:end].min())-1))
                if y1-y0 < 3:
                    continue
                mid = (y0+y1)//2
                y0,y1 = max(y0, mid-38),min(y1, mid+38)
                x0,x1 = int(xs[start]),int(xs[end-1])+1
                tile = image.crop((x0-a+ox,y0-b+oy,x1-a+ox,y1-b+oy)).convert("RGB")
                count = _mark_count(tile)
                rank = (min(count,8),tile.width*tile.height)
                if count and (best is None or rank>best[0]):
                    best = (rank, tile, [x0,y0,x1,y1], count)
        if best:
            chosen.append(best[1:])
    return chosen


def prepare_focus(image, part, well, interval, tracks, axis, root):
    a,b,c,d = part["source_bbox_px"]
    ox,oy = part["image_origin_px"]
    (xt,yt),(xb,yb) = [interval[k]["source_px"] for k in ("top","bottom")]
    left,right = max(a,floor(min(xt,xb)-255)),min(c,ceil(max(xt,xb)+256))
    pad = max(20,min(55,round((yb-yt)*.22)))
    top,bottom = max(b,floor(yt)-pad),min(d,ceil(yb)+pad+1)
    if right<=left or bottom<=top or yb<=yt:
        return None
    view = image.crop((left-a+ox,top-b+oy,right-a+ox,bottom-b+oy)).convert("RGB")
    scale = min(1.7,745/view.width,480/view.height)
    view = view.resize((max(1,round(view.width*scale)),max(1,round(view.height*scale))),
                       Image.Resampling.NEAREST if scale>=1 else Image.Resampling.LANCZOS)
    thin = yb-yt <= 3
    band = _connected_band(part,well["id"],interval,tracks,np.arange(left,right))
    details = _native_details(image,part,interval,band)
    # An empty thin card must never invite a guess from material outside the target.
    readable = not thin or any(count>=2 for _,_,count in details)
    card = Image.new("RGB",(view.width+49,view.height+28),"white")
    card.paste(view,(47,22))
    pen=ImageDraw.Draw(card)
    font=ImageFont.load_default(size=16)
    pen.text((6,2),f"Well {well.get('number') or '?'}  /  i{interval['order']:02}",fill="#3e4050",font=font)

    def pos(x,y):
        return 47+round((x-left)*scale),22+round((y-top)*scale)

    shaft_y=np.linspace(top,bottom-1,70)
    shaft_x=a+axis_x(axis,shaft_y-b)
    for valid in ([shaft_y<yt-3/scale,shaft_y>yb+3/scale] if thin else [np.ones(len(shaft_y),dtype=bool)]):
        path=[pos(x,y) for x,y in zip(shaft_x[valid],shaft_y[valid])]
        if len(path)>1:
            pen.line(path,fill=INK,width=3)
    if band is not None and not thin:
        bx,upper,lower=band
        use=(bx>=min(xt,xb)-176)&(bx<=max(xt,xb)+176)&(upper>top+3/scale)&(lower<bottom-4/scale)&((lower-upper)*scale>=10)
        # A gap can split the visible span. Only outline the run containing both shaft endpoints.
        l,r=sorted((round(xt)-int(bx[0]),round(xb)-int(bx[0])))
        if 0<=l<=r<len(bx) and use[l:r+1].all():
            stops=np.flatnonzero(~use)
            l=int(stops[stops<l][-1]+1) if (stops<l).any() else 0
            r=int(stops[stops>r][0]) if (stops>r).any() else len(bx)
            if r-l>=20:
                up=[pos(x,y-3/scale) for x,y in zip(bx[l:r],upper[l:r])]
                down=[pos(x,y+3/scale) for x,y in zip(bx[l:r],lower[l:r])]
                pen.line(up,fill=INK,width=3)
                pen.line(down,fill=INK,width=3)
                for idx in (0,-1):
                    x,y0=up[idx];_,y1=down[idx]
                    for y in range(y0,y1,8):
                        pen.line((x,y,x,min(y+4,y1)),fill=INK,width=2)
    for tag,x,y,offset in (("A",xt,yt,-1),("B",xb,yb,1)):
        px,py=pos(x,y)
        pen.text((5,max(16,min(card.height-19,py+(-16 if offset<0 else 1)))),tag,fill=INK,font=font)
        pen.line((25,py,42,py),fill=INK,width=2)
        if thin or (yb-yt)*scale<12:
            pen.line((px-10,py+offset*3,px-4,py+offset*3),fill=INK,width=2)
        else:
            pen.ellipse((px-4,py-4,px+4,py+4),outline=INK,width=2)
    stem="panels/"+interval["id"].replace(":","-")+"-focus"
    card.save(root/(stem+".png"),compress_level=2)
    meta={"image":stem+".png","sha256":sha256(root/(stem+".png")),"thin":thin,"readable":readable,
          "source_bbox_px":[left,top,right,bottom],"detail_source_boxes_px":[box for _,box,_ in details]}
    if details:
        zoom=Image.new("RGB",(sum(t.width*2 for t,_,_ in details)+10*(len(details)-1),
                              max(t.height*2 for t,_,_ in details)),"white")
        offset=0
        for tile,_,_ in details:
            zoom.paste(tile.resize((tile.width*2,tile.height*2),Image.Resampling.NEAREST),(offset,0))
            offset+=tile.width*2+10
        name=stem+"-detail.png"
        zoom.save(root/name,compress_level=2)
        meta["detail"]={"image":name,"sha256":sha256(root/name)}
    return meta
