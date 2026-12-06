"""Classify native sheet ROIs using full-sheet layer masks or sheet polygons."""
import argparse,hashlib,json
from pathlib import Path
from PIL import Image
from contextual import ContextConfig,ContextLayerClassifier,polygon_mask,rectangle_mask

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sheet',type=Path);parser.add_argument('regions',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--model-root',type=Path,default=Path(__file__).resolve().parent/'model')
    parser.add_argument('--context-size',type=int,nargs=2,default=(192,96),metavar=('WIDTH','HEIGHT'))
    parser.add_argument('--boundary-margin',type=int,default=1);parser.add_argument('--save-crops',type=Path)
    parser.add_argument('--diagnostic-rectangles',action='store_true',help='Explicitly allow parent_bbox diagnostics; such outputs always require review')
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Choose a new output file')
    if args.save_crops and args.save_crops.exists():raise ValueError('Choose a new crop directory')
    import torch
    torch.set_num_threads(4)
    rows=json.loads(args.regions.read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list):raise ValueError('Regions JSON must be a list')
    config=ContextConfig(target_size=tuple(args.context_size),boundary_margin=args.boundary_margin);model=ContextLayerClassifier(args.model_root,config)
    out=[]
    with Image.open(args.sheet) as source:
        sheet=source.convert('RGB')
        for index,row in enumerate(rows):
            count=sum(key in row for key in ['layer_mask','layer_polygon','parent_bbox'])
            if count>1:raise ValueError('Specify only one mask source per region')
            source_kind='missing';mask=None
            if 'layer_mask' in row:
                with Image.open(args.regions.parent/row['layer_mask']) as im:mask=im.copy()
                source_kind=row.get('mask_source','provided_mask')
            elif 'layer_polygon' in row:
                mask=polygon_mask(sheet.size,row['layer_polygon'],row.get('layer_holes',[]));source_kind=row.get('mask_source','provided_polygon')
            elif 'parent_bbox' in row:
                if not args.diagnostic_rectangles:raise ValueError('A parent_bbox is a diagnostic rectangle; add --diagnostic-rectangles explicitly')
                mask=rectangle_mask(sheet.size,row['parent_bbox']);source_kind='diagnostic_rectangle'
            prediction,prepared=model.predict_on_sheet(sheet,row['bbox'],mask,mask_source=source_kind,return_prepared=True)
            record=dict(region=row.get('region',str(index)),result=prediction)
            if args.save_crops and prepared.ready:
                args.save_crops.mkdir(parents=True,exist_ok=True)
                # Names are indexes, never paths provided by an external region id.
                prepared.image.save(args.save_crops/f'{index:04}_context.png');prepared.mask.save(args.save_crops/f'{index:04}_mask.png')
                from lithology.preprocessing import normalize_patch
                patch_files=[]
                for patch_index,box in enumerate(prediction.get('patch_boxes',[])):
                    file=f'{index:04}_patch_{patch_index:02}.png';normalize_patch(prepared.image.crop(tuple(box))).save(args.save_crops/file);patch_files.append(file)
                record['saved_crop_index']=index;record['saved_native_window_files']=patch_files
            out.append(record)
    result=dict(sheet=str(args.sheet),sheet_file_sha256=hashlib.sha256(args.sheet.read_bytes()).hexdigest(),coordinate_frame='native supplied sheet pixels; half-open bounding boxes',context_config=dict(target_size=list(config.target_size),boundary_margin=config.boundary_margin,min_coverage=config.min_coverage),regions=out)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'regions':len(out),'classified':sum(r['result']['prediction'] is not None for r in out),'review':sum(r['result']['review_required'] for r in out)},ensure_ascii=False))
if __name__=='__main__':main()
