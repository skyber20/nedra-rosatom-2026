"""Regression cases for thin layers, native pixels and structurally sparse reference banks."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image,ImageDraw

from windows import contexts,image_windows
from lithology.evidence import ReferenceBank


class WindowTests(unittest.TestCase):
    def test_thin_layer_between_old_grid_rows_is_sampled(self):
        image=Image.new("RGB",(620,77),"white")
        draw=ImageDraw.Draw(image)
        for x in range(10,610,35):
            draw.arc((x,25,x+14,41),0,290,fill="black",width=2)
        mask=Image.new("L",image.size,0)
        ImageDraw.Draw(mask).rectangle((5,21,614,44),fill=255)
        prepared=contexts(image,mask,{"split":"inference"})
        self.assertTrue(prepared)
        patches=image_windows(image,mask,{"split":"inference"})
        self.assertGreaterEqual(len(patches),3)

    def test_allowed_pixels_are_native_and_other_pixels_white(self):
        rng=np.random.default_rng(42)
        array=rng.integers(0,200,(120,450,3),dtype=np.uint8)
        image=Image.fromarray(array)
        mask=Image.new("L",image.size,0)
        ImageDraw.Draw(mask).polygon([(0,20),(449,40),(449,100),(0,80)],fill=255)
        for p in contexts(image,mask,{"split":"inference"}):
            l,t,r,b=p.metadata["context_bbox"]
            actual=np.asarray(p.image);allowed=np.asarray(p.mask)>0
            self.assertTrue(np.array_equal(actual[allowed],array[t:b,l:r][allowed]))
            self.assertTrue(np.all(actual[~allowed]==255))

    def test_two_references_cannot_meet_three_of_five_votes(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"bank.npz"
            features=np.array([[1.,0.],[.99,.01],[.98,.02],[.97,.03],[.96,.04]],dtype=np.float32)
            features/=np.linalg.norm(features,axis=1,keepdims=True)
            np.savez(p,features=features,labels=np.array([0,0,1,1,1]),
                     paths=np.array(["a","b","c","d","e"]),names=np.array(["tuff","other"]))
            bank=ReferenceBank(p,["tuff","other"])
            result=bank.compare(features[:1],0,k=5)
            self.assertEqual(result["class_examples"],2)
            self.assertEqual(result["votes_required"],3)
            self.assertFalse(result["supported"][0])


if __name__=="__main__":
    unittest.main()
