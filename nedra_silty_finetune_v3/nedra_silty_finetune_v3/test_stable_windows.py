"""Semantic invariants for fixed-frame extraction; no field labels used."""
import unittest
import numpy as np
from PIL import Image,ImageDraw
from stable_windows import WindowConfig,extract_windows
class StableWindowTests(unittest.TestCase):
 def texture(self,size=(800,80)):
  im=Image.new('RGB',size,'white');d=ImageDraw.Draw(im)
  for y in range(12,size[1],20):
   for x in range(10,size[0],24):d.line((x,y,x+12,y),fill='black',width=2)
  return im
 def test_artifact_holes_never_move_or_shrink_frames(self):
  im=self.texture();a=Image.new('L',im.size,255);b=a.copy();ImageDraw.Draw(b).rectangle((130,0,180,30),fill=0);cfg=WindowConfig(stride_fraction=1/6)
  old=extract_windows(im,a,cfg);new=extract_windows(im,b,cfg);self.assertEqual([box for p,box in old],[box for p,box in new]);self.assertTrue(all(box[3]-box[1]==80 for p,box in new))
 def test_source_scale_and_exclusions_are_exact(self):
  im=self.texture();mask=Image.new('L',im.size,255);ImageDraw.Draw(mask).rectangle((160,5,205,45),fill=0);array=np.asarray(im).copy();array[np.asarray(mask)==0]=255
  for patch,(l,t,r,b) in extract_windows(im,mask,WindowConfig(stride_fraction=.25)):
   expected=np.full((192,192,3),255,dtype=np.uint8);ww=r-l;hh=b-t;expected[(192-hh)//2:(192-hh)//2+hh,(192-ww)//2:(192-ww)//2+ww]=array[t:b,l:r];np.testing.assert_array_equal(np.asarray(patch),expected)
 def test_sparse_thin_component_cannot_fall_between_grid_rows(self):
  im=self.texture((800,250));mask=Image.new('L',im.size);ImageDraw.Draw(mask).rectangle((0,100,799,125),fill=255);out=extract_windows(im,mask,WindowConfig(stride_fraction=1/6));self.assertTrue(out);self.assertTrue(all(np.asarray(mask)[b[1]:b[3],b[0]:b[2]].any() for p,b in out))
 def test_blank_empty_and_too_small_return_no_windows(self):
  for size in [(500,150),(30,100),(500,10)]:
   blank=Image.new('RGB',size,'white');self.assertEqual(extract_windows(blank,Image.new('L',size,255)),[])
  im=self.texture();self.assertEqual(extract_windows(im,Image.new('L',im.size)),[])
 def test_context_count_is_bounded_and_order_is_deterministic(self):
  im=self.texture((2100,700));mask=Image.new('L',im.size,255);cfg=WindowConfig(stride_fraction=1/6,max_windows=17);a=extract_windows(im,mask,cfg);b=extract_windows(im,mask,cfg);self.assertEqual(len(a),17);self.assertEqual([box for p,box in a],[box for p,box in b]);self.assertTrue(all(p.size==(192,192) for p,box in a))
 def test_dense_stride_retains_whole_interior_symbols(self):
  im=self.texture((900,80));mask=Image.new('L',im.size,255);boxes=[b for p,b in extract_windows(im,mask,WindowConfig(stride_fraction=1/6))]
  for x in range(10,875,24):self.assertTrue(any(l<=x and r>=x+13 and t<=12 and b>=14 for l,t,r,b in boxes))
 def test_invalid_mask_dimensions_are_rejected(self):
  with self.assertRaises(ValueError):extract_windows(self.texture(),Image.new('L',(30,30)))
if __name__=='__main__':unittest.main()
