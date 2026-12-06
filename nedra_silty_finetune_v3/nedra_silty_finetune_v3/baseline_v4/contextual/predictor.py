"""Mask-aware context adapter around the unchanged six-class classifier."""
from pathlib import Path
from .geometry import ContextConfig,prepare_context

DEFAULT_MODEL=Path(__file__).resolve().parents[1]/'model'

class ContextLayerClassifier:
    def __init__(self,model_root=DEFAULT_MODEL,config=None,*,classifier=None):
        self.config=config or ContextConfig()
        if classifier is None:
            from lithology.predict import LayerClassifier
            classifier=LayerClassifier(root=model_root)
        self.classifier=classifier
    def predict_on_sheet(self,sheet,bbox,layer_mask=None,*,mask_source='provided',return_prepared=False):
        prepared=prepare_context(sheet,bbox,layer_mask,self.config,mask_source=mask_source)
        if not prepared.ready:
            result=dict(status='unknown',prediction=None,candidate=None,top3=[],review_required=True,review_reasons=prepared.metadata['review_reasons'],patch_count=0,patch_boxes=[],patch_boxes_global=[],context=prepared.metadata)
        else:
            result=self.classifier.predict(prepared.image,prepared.mask)
            left,top,_,_=prepared.metadata['context_bbox']
            result['patch_boxes_global']=[[left+l,top+t,left+r,top+b] for l,t,r,b in result.get('patch_boxes',[])]
            result['context']=prepared.metadata
        if mask_source=='diagnostic_rectangle':
            # Keep raw candidates for diagnosis, never portray a rectangle as a verified layer.
            result['prediction']=None;result['status']='unknown';result['review_required']=True
            result['review_reasons']=list(dict.fromkeys([*result.get('review_reasons',[]),'unverified_rectangle_support']))
        return (result,prepared) if return_prepared else result
