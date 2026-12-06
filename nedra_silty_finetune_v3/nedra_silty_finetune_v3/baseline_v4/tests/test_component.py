"""Whole-mask sampling must stay in the component identified by the caller's seed."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image,ImageDraw

from contextual import ContextConfig
from predict_layer import MaskLayerClassifier


class ComponentTests(unittest.TestCase):
    def test_seed_does_not_jump_to_larger_disconnected_region(self):
        image=Image.fromarray(np.random.default_rng(42).integers(0,200,(240,760,3),dtype=np.uint8))
        mask=Image.new("L",image.size,0)
        draw=ImageDraw.Draw(mask)
        draw.rectangle((10,20,260,210),fill=255)
        draw.rectangle((330,1,750,239),fill=255)
        api=object.__new__(MaskLayerClassifier)
        api.adapter=SimpleNamespace(config=ContextConfig(target_size=(512,192)),
            classifier=SimpleNamespace(model=None,classes={},policy={},bank=None))
        def capture(model,patches,boxes,classes,**kwargs):
            self.assertTrue(boxes)
            self.assertTrue(all(b[2]<=261 for b in boxes))
            return {}
        with patch("predict_layer.classify_patches",side_effect=capture):
            api.predict_on_sheet(image,[70,80,118,100],mask)


if __name__=="__main__":
    unittest.main()
