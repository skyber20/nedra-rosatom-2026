from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw
import unittest
from unittest.mock import patch
import torch
from ultralytics import YOLO
from all_layers import AllLayersClassifier,ROOT,resolve_legend


def test_every_catalog_entry_is_reachable(api):
    entries=api.catalog['entries']
    assert len(entries)==230 and len({e['parent_legend_id'] for e in entries})==207
    assert len(api.names)==82
    assert set(api.names)=={e['class_id'] for e in entries}
    assert {e['variant'] for e in entries if e['parent_legend_id']=='P3_16'}=={1,2,3,4}
    for e in entries:assert (ROOT/e['symbol']).exists() and e['dark_pixels']>=3

def test_legend_restriction_and_linear_symbols(api):
    for part in api.parts:
        _,entries=api.entries(part,'layer');assert all(e['legend_part']==part and not e['requires_geometry'] for e in entries)
        scores,indices,selected,_=api.predict_features(api.ref_x[:2],part)
        assert scores.shape==(2,len(indices))
        np.testing.assert_allclose(scores.sum(1),1,atol=1e-5)
        assert {api.names[i] for i in indices}=={e['class_id'] for e in selected}
    _,es=api.entries('17905','linear_feature');assert {e['entry_id'] for e in es}=={'F17905_15_v1','F17905_15_v2'}

def test_source_routing(api):
    for value,expected in [('18108.pdf','18108'),('folder3','3'),('Папка 3.pdf','3'),('part2','2')]:
        assert resolve_legend(value,['1','2','3','18108'])==expected

def test_unknown_source_fails(api):
    with unittest.TestCase().assertRaises(ValueError):api.entries('another_file.pdf')

def test_v4_backbone_preserved_exactly(api):
    model=YOLO(ROOT/'baseline_v4/model/weights/lithology.pt')
    source=model.model.state_dict();expanded=api.model.model.state_dict()
    for key,v in source.items():
        if '.linear.' not in key:assert torch.equal(v,expanded[key]),key
    assert hashlib.sha256((ROOT/'baseline_v4/model/weights/lithology.pt').read_bytes()).hexdigest()==api.report['base_weights_sha256']

def test_mask_shape_and_bbox_validation(api):
    sheet=Image.new('RGB',(500,200),'white');mask=Image.new('L',(500,200),255)
    with unittest.TestCase().assertRaises(ValueError):api.predict_on_sheet(sheet,[-1,2,60,20],mask,'2')
    with unittest.TestCase().assertRaises(ValueError):api.predict_on_sheet(sheet,[2,2,60,20],mask.crop((0,0,100,100)),'2')
    r=api.predict_on_sheet(sheet,[2,2,60,20],Image.new('L',sheet.size,0),'2')
    assert r['candidate'] is None

def test_disconnected_layer_component_is_isolated(api):
    sheet=Image.new('RGB',(700,150),'white');d=ImageDraw.Draw(sheet)
    for x in range(10,690,25):d.line((x,25,x+12,60),fill='black',width=2)
    mask=Image.new('L',sheet.size,0);m=ImageDraw.Draw(mask);m.rectangle((5,10,250,130),fill=255);m.rectangle((400,10,690,130),fill=255)
    with patch.object(api,'_predict',side_effect=lambda patches,boxes,*args:dict(boxes=boxes,patches=patches)):
        result=api.predict_on_sheet(sheet,[20,25,68,35],mask,'2')
    assert result['boxes']
    # A fixed frame may extend beyond the component; those pixels must be white.
    # Verify actual model inputs rather than assuming an adaptively cropped bbox.
    support=np.zeros((sheet.height,sheet.width),bool);support[10:131,5:251]=True
    for im,(l,t,r,b) in zip(result['patches'],result['boxes']):
        expected=np.asarray(sheet.crop((l,t,r,b))).copy();expected[~support[t:b,l:r]]=255
        canvas=np.full((192,192,3),255,dtype=np.uint8);hh=b-t;ww=r-l
        canvas[(192-hh)//2:(192-hh)//2+hh,(192-ww)//2:(192-ww)//2+ww]=expected
        np.testing.assert_array_equal(np.asarray(im),canvas)


class ExpandedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4);cls.api=AllLayersClassifier()

for _name,_function in list(globals().items()):
    if _name.startswith('test_') and callable(_function):
        setattr(ExpandedTests,_name,lambda self,fn=_function:fn(self.api))
del _name,_function

if __name__=='__main__':unittest.main()
