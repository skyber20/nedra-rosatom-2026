import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from well_processor.interval_focus import prepare_focus
from well_processor.legend_vlm import _review_focus, ImageEvidenceError


class FocusTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "panels").mkdir()
        self.well = {"id":"w1", "number":"123"}
        self.axis = {"points":[[230,0],[240,180]]}
        self.part = {"source_bbox_px":[100,200,600,380], "image_origin_px":[0,0],
                     "sampling_axes":[("w1",self.axis),("w2",{"x":310})]}
        self.image = Image.new("RGB",(500,180),"white")
        pen = ImageDraw.Draw(self.image)
        pen.line((310,0,310,179),fill="black")
        self.xs = np.arange(500)

    def build(self, roof, floor, *, marks=False, missing=False):
        roof=np.broadcast_to(roof,(500,));floor=np.broadcast_to(floor,(500,))
        if marks:
            pen=ImageDraw.Draw(self.image)
            for x in range(35,180,22):
                for y in range(66,98,12):
                    pen.rectangle((x,y,x+2,y+2),fill="black")
        tracks=[np.column_stack((self.xs,v)) for v in (roof,floor)]
        px=235
        interval={"id":"w1:i01","order":1,"top":{"source_px":[335,200+float(roof[px])],"track":0},
                  "bottom":{"source_px":[335,200+float(floor[px])],"track":None if missing else 1}}
        return prepare_focus(self.image,self.part,self.well,interval,tracks,self.axis,self.root)

    def review(self,rows,cards,chat):
        request={"wells":[{"intervals":[{"id":r["interval_id"],"focus":c} for r,c in zip(rows,cards)]}]}
        args=SimpleNamespace(request=self.root,endpoint="test",model="test",timeout=10)
        _review_focus(args,request,rows,[{"type":"image_url"}],[{"code":"X","pattern":"точка"}],{"X"},None,"none",chat,1)

    def test_wide_context_contains_neighbor_but_zoom_stays_inside_contacts(self):
        card=self.build(46,111,marks=True)
        self.assertLess(card["source_bbox_px"][0],335)
        self.assertGreater(card["source_bbox_px"][2],410)
        self.assertTrue(card["detail_source_boxes_px"])
        for x0,y0,x1,y1 in card["detail_source_boxes_px"]:
            self.assertLess(x1,(335+410)/2)
            self.assertGreater(y0,246)
            self.assertLess(y1,311)
        missing=self.build(46,111,missing=True)
        self.assertFalse(missing["detail_source_boxes_px"])

    def test_three_pixels_with_and_without_visible_print_on_connected_flank(self):
        blank=self.build(79,82)
        self.assertFalse(blank["readable"])
        row={"interval_id":"w1:i01","code":"X","evidence":"точки"}
        self.review([row],[blank],lambda *a,**kw:self.fail("empty layer was requested"))
        self.assertIsNone(row["code"])
        self.assertEqual(row["vlm_candidate_code"],"X")
        lower=81+np.clip((231-self.xs),0,25)
        upper=78-np.clip((231-self.xs),0,25)
        wide=self.build(upper,lower,marks=True)
        self.assertTrue(wide["thin"] and wide["readable"])
        self.assertIn("detail",wide)

    def test_only_eligible_intervals_are_retried_and_optional_failure_is_local(self):
        card=self.build(46,111,marks=True)
        rows=[{"interval_id":f"id{j}","code":None,"evidence":"primary"} for j in range(8)]
        rows[0]["code"]="X"
        rows[1]["geometry_review"]=True
        rows[2]["mixed_lithology"]=True
        calls=[]
        def fake(endpoint,model,key,content,timeout,**kwargs):
            ident=content[0]["text"].split("\ninterval_id=")[1].splitlines()[0]
            calls.append(ident)
            self.assertEqual(len(content),4)
            if ident=="id3":raise TimeoutError()
            return {"labels":[{"interval_id":ident,"code":"X","evidence":"целые точки"}]}
        self.review(rows,[card]*8,fake)
        self.assertEqual(calls,["id3","id4","id5","id6"])
        self.assertEqual(rows[3]["focus_status"],"unavailable")
        self.assertEqual(rows[4]["focus_status"],"identified")
        self.assertIsNone(rows[7]["code"])
        self.assertNotIn("focus_status",rows[0])

    def test_tampered_card_is_an_integrity_error(self):
        card=self.build(46,111)
        (self.root/card["image"]).write_bytes(b"changed")
        with self.assertRaises(ImageEvidenceError):
            self.review([{"interval_id":"i","code":None,"evidence":"x"}],[card],lambda *a:None)
