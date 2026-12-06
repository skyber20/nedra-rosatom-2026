import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from well_processor.hatching import compare_profiles, interval_hatching, observe, prompt_evidence, summarize
from well_processor.legend_reference import _swatch_profiles, located_hatching, prepare_legend
from well_processor.records import read_json, sha256, write_json


PITCH = {"horizontal": .2, "vertical": .3}


def strokes():
    image = Image.new("RGB", (100,55), "white")
    draw = ImageDraw.Draw(image)
    for y in (8,22,36):
        for x in (8,33,58):
            draw.rectangle((x,y,x+9,y+1),fill="black")
    return image


class HatchMeasurementsTest(unittest.TestCase):
    def test_native_lengths_clear_gaps_centre_and_row_steps(self):
        image = strokes()
        draw = ImageDraw.Draw(image)
        draw.line((0,46,12,46),fill="black",width=2)  # cut at the left border
        draw.line((69,47,90,47),fill="red",width=3)
        result = summarize([observe(image, (500,200), PITCH)])
        horizontal = result["families"]["horizontal"]
        for name,n,px,mm in [("length",9,10,2),("gap",6,15,3),("pitch",6,25,5),("row_pitch",2,14,4.2)]:
            self.assertEqual(horizontal[name],{"n":n,"px":[px]*3,"mm":[mm]*3})
        self.assertEqual(result["examples_source_px"]["horizontal"][0]["center_px"], [512.5,208.5])
        vertical = summarize([observe(image.transpose(Image.Transpose.TRANSPOSE), pitch=PITCH)])["families"]["vertical"]
        self.assertEqual(vertical["length"]["mm"],[3]*3)
        self.assertEqual(vertical["row_pitch"]["mm"],[2.8]*3)

    def test_intervening_dot_never_increases_clear_gap_or_count(self):
        image = strokes()
        ImageDraw.Draw(image).ellipse((22,7,26,11), fill="black")
        h = summarize([observe(image)])["families"]
        self.assertEqual(h["horizontal"]["gap"]["n"], 5)
        self.assertIsNone(h["horizontal"]["gap"]["mm"])
        self.assertEqual(h["dot"]["diameter"]["n"],1)

    def test_diagonal_with_unequal_physical_axes_and_truncated_line(self):
        image = Image.new("RGB",(80,50),"white")
        draw = ImageDraw.Draw(image)
        for x in (8,25,42):
            draw.line((x,8,x+8,16),fill="black")
        draw.line((0,35,79,35),fill="black")
        result = summarize([observe(image,pitch=PITCH)])["families"]
        size = result["descending"]["length"]
        self.assertAlmostEqual(size["mm"][1],9*np.hypot(.2,.3), places=3)
        span = result["horizontal_span"]
        self.assertEqual(span["length_lower_bound"]["px"],[80]*3)
        self.assertNotIn("length",span)

    def test_same_pattern_scanned_at_twice_the_resolution(self):
        small = strokes()
        larger = small.resize((small.width*2,small.height*2),Image.Resampling.NEAREST)
        a = summarize([observe(small,pitch=PITCH)])
        b = summarize([observe(larger,pitch={axis:v/2 for axis,v in PITCH.items()})])
        for key,value in a["families"]["horizontal"].items():
            self.assertEqual(value["mm"],b["families"]["horizontal"][key]["mm"])
            self.assertAlmostEqual(value["px"][1]*2,b["families"]["horizontal"][key]["px"][1])

    def test_legacy_print_pitch_uses_pdf_page_units_and_raster_identity(self):
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import NameObject, NumberObject
        from well_processor.source import recorded_pixel_pitch

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB",(40,20),"white").save(root/"old.pdf")
            writer = PdfWriter()
            page = writer.add_page(PdfReader(root/"old.pdf").pages[0])
            page[NameObject("/UserUnit")] = NumberObject(2)
            key = next(iter(page["/Resources"]["/XObject"]))
            writer.write(root/"page.pdf")
            meta = dict(method="native_pdf_jpeg",page_file="page.pdf",pdf_image=key,
                        size_px=[40,20],pdf_placement_pt=[5,10,77,28])
            pitch = recorded_pixel_pitch(meta,root)
            self.assertAlmostEqual(pitch["horizontal"],1.27)
            self.assertAlmostEqual(pitch["vertical"],.635)
            self.assertIsNone(recorded_pixel_pitch(dict(meta,size_px=[20,40]),root))
            self.assertIsNone(recorded_pixel_pitch(dict(meta,page_file="missing.pdf"),root))

    def test_wave_is_measured_across_its_two_ends(self):
        image = Image.new("RGB",(75,70),"white")
        draw = ImageDraw.Draw(image)
        for y in (12,32,52):
            for x in range(37):
                top = round(y+4*np.sin(x*np.pi/18))
                draw.line((8+x,top,8+x,top+1),fill="black")
        families = summarize([observe(image,pitch=PITCH)])["families"]
        self.assertNotIn("horizontal",families)
        self.assertEqual(families["horizontal_wave"]["span_x"]["mm"],[7.4]*3)
        self.assertGreater(families["horizontal_wave"]["relief_y"]["px"][1],5)

    def test_native_flanks_and_track_coordinates(self):
        image = Image.new("RGB",(450,115),"white")
        d = ImageDraw.Draw(image)
        for x in range(8,430,25):
            for offset in (12,20,28):
                y = 12+x//12 + offset
                d.line((x,y,x+9,y),fill="black",width=2)
        d.line((225,0,225,114),fill="black",width=4)
        paths = [np.array([[x,12+x/12+offset,1] for x in range(450)]) for offset in (0,40)]
        row = {"top":{"source_px":[1225,231],"unet_track":0}, "bottom":{"source_px":[1225,271],"unet_track":1}}
        result = interval_hatching(image,(1000,200),row,PITCH,paths)
        self.assertEqual(result["bounds"],"two_traces")
        self.assertEqual(result["families"]["horizontal"]["length"]["px"],[10]*3)
        self.assertNotIn("vertical",result["families"])
        self.assertTrue(all(b[2] <= 1225-16 for b in result["source_boxes_px"]["left"]))
        self.assertTrue(all(b[0] >= 1225+16 for b in result["source_boxes_px"]["right"]))
        for flank in result["flanks"].values():
            self.assertGreater(flank["families"]["horizontal"]["length"]["n"],5)

    def test_two_depth_bands_count_a_stroke_once_in_a_pinching_layer(self):
        image = Image.new("RGB",(500,390),"white")
        ImageDraw.Draw(image).rectangle((55,54,70,55),fill="black")
        roof = np.full(500,20)
        base = np.interp(np.arange(500),[0,110,250,499],[80,80,360,360])
        traces = [np.column_stack((np.arange(500),ys,np.ones(500))) for ys in (roof,base)]
        row = {"top":{"source_px":[250,20],"unet_track":0}, "bottom":{"source_px":[250,360],"unet_track":1}}
        profile = interval_hatching(image,(0,0),row,PITCH,traces)
        self.assertEqual(profile["families"]["horizontal"]["length"]["n"],1)
        self.assertEqual(profile["status"],"few_marks")

    def test_atlas_is_one_to_one_and_proposed_boxes_remain_unverified(self):
        image = strokes()
        with self.assertRaisesRegex(ValueError,"1:1"):
            _swatch_profiles(image,{"A":[1,1,30,20]},{"A":[21,21,51,41]},PITCH,"test")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image.save(root/"native.png")
            native = {"native_raster":{"image":"native.png","sha256":sha256(root/"native.png"),"pixel_pitch_mm":PITCH}}
            rows = [{"code":"ok","sample_box_1000":[0,90,260,340]},
                    {"code":"bad","sample_box_1000":[999,700,2,400]},
                    {"code":"wrong","sample_box_1000":"text"}]
            result = located_hatching(root,native,rows)
            self.assertEqual(result["location_source"],"vlm_proposed_interiors")
            self.assertEqual(set(result["codes"]),{"ok"})
            self.assertEqual(result["codes"]["ok"]["source_box_px"],[0,5,26,19])
            rows.append({"code":"ambiguous","sample_box_1000":rows[0]["sample_box_1000"]})
            self.assertEqual(located_hatching(root,native,rows)["codes"],{})

    def test_numeric_comparison_units_repeats_and_retry_subset(self):
        image = strokes()
        known = summarize([observe(image,pitch=PITCH)])
        unknown = summarize([observe(image)])
        half_pitch = {axis:value/2 for axis,value in PITCH.items()}
        half = summarize([observe(image,pitch=half_pitch)])
        self.assertEqual(compare_profiles({"A":known},half)["horizontal"]["A"]["size_delta_mm"],-1)
        delta = compare_profiles({"A":known},unknown)["horizontal"]["A"]
        self.assertNotIn("size_delta_mm",delta)
        self.assertEqual(delta["gap_to_size_delta"],0)
        small = summarize([observe(image.crop((0,0,25,16)),pitch=PITCH)])
        self.assertEqual(compare_profiles({"A":known},small),{})
        legend = {"codes":{"A":known},"paper_pixel_pitch_mm":PITCH,"location_source":"registered_native_crops"}
        p = dict(unknown,bounds="axis_band",paper_pixel_pitch_mm=None,flanks={"left":unknown,"right":small})
        prompt = prompt_evidence(legend,{"first":p,"pending":p},["pending"])
        wire = json.loads(prompt.splitlines()[-1])
        self.assertEqual(list(wire["intervals"]),["pending"])
        self.assertEqual(wire["intervals"]["pending"]["unit"],"px")
        self.assertEqual(wire["legend"]["A"]["unit"],"mm")
        self.assertEqual(wire["intervals"]["pending"]["differences"]["horizontal"]["A"],delta)

    def test_primary_and_closeup_send_measurements_for_requested_intervals(self):
        from well_processor.legend_vlm import label

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = strokes()
            image.save(root/"context.png")
            picture = {"image":"context.png","sha256":sha256(root/"context.png")}
            ids = ["w:i01","w:i02"]
            roof,base = {"source_px":[50,0]}, {"source_px":[50,54]}
            data = [{"id":i,"top":roof,"bottom":base,"hatch_measurements":
                     interval_hatching(image,(0,0),dict(top=roof,bottom=base),PITCH)} for i in ids]
            batch = dict(picture,interval_ids=ids,detail=dict(picture,interval_ids=ids))
            well = dict(id="w",number="1",intervals=data,panels=dict(context=picture["image"],
                        context_sha256=picture["sha256"],batches=[batch]))
            write_json(root/"request.json",dict(schema="nedra/develop-request-v1",legend=prepare_legend(root),wells=[well]))
            calls = []
            def reply(endpoint,model,key,content,timeout,**settings):
                wire = json.loads(content[0]["text"].splitlines()[-1])
                calls.append(wire)
                return {"labels":[{"interval_id":i,"evidence":"Штрих","code":None if i==ids[1] and len(calls)==1 else "P1_08"}
                                  for i in wire["intervals"]]}
            args = SimpleNamespace(request=root,output=root/"out.json",endpoint="https://example.test/v1",
                                   model="unittest",timeout=2,api_key="unused")
            with patch("well_processor.legend_vlm._chat",side_effect=reply):
                label(args)
            self.assertEqual([list(c["intervals"]) for c in calls],[ids,ids[1:]])
            self.assertEqual(calls[0]["legend"]["P1_08"]["horizontal"]["length"][0],8)
            self.assertEqual(calls[0]["intervals"][ids[1]],calls[1]["intervals"][ids[1]])
            self.assertTrue(all(r["code"]=="P1_08" for r in read_json(args.output)["labels"]))

    def test_visual_reader_binds_short_ids_to_each_wells_native_scale(self):
        from well_processor.visual_reader import label_request

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = strokes()
            image.save(root/"panel.png")
            picture = {"image":"panel.png","sha256":sha256(root/"panel.png")}
            wells = []
            for n in (1,2):
                key = f"w{n}:i01"
                ends = {"top":{"source_px":[50,0]}, "bottom":{"source_px":[50,54]}}
                pitch = {axis:n*v for axis,v in PITCH.items()}
                data = dict(id=key,hatch_measurements=interval_hatching(image,(0,0),ends,pitch),**ends)
                wells.append(dict(number=str(n),intervals=[data],
                                  panels={"batches":[dict(picture,interval_ids=[key])]}))
            write_json(root/"request.json",dict(schema="nedra/develop-request-v1",legend=prepare_legend(root),wells=wells))
            measured = []
            def classify(config,reference,fragments,ids,codes,*,prompt,timeout):
                wire = json.loads(prompt.splitlines()[-1])
                self.assertEqual(list(wire["intervals"]),["i01"])
                self.assertIn("P1_08",wire["legend"])
                measured.append(wire["intervals"]["i01"]["horizontal"]["length"][1])
                return {"rows":[{"id":"i01","seen":"штрих","mixed":False,"code":"P1_08"}]}
            with patch("well_processor.visual_reader.classify",side_effect=classify):
                label_request(root,root/"result.json",{"VLM_MODEL":"test"},workers=1)
            self.assertEqual(measured,[2.,4.])
