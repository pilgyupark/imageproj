"""Semiconductor teaching track: original SEM bytes and explicit synthetic patterns."""
from pathlib import Path
from time import perf_counter
import hashlib
import json

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image

from .data import ROOT, boxes_from_mask

CLASSES = [1, 3, 4, 6]


def sem_dataset(include_reference=False):
    base = ROOT / 'data/carinthia_s'
    table = pd.read_csv(base / 'manifest.csv')
    table['file'] = table.path.map(lambda p: str(base / p))
    table['mask_file'] = table['mask'].map(lambda p: str(base / p))
    return table if include_reference else table[table.split != 'reference'].copy()


def sem_image(row):
    with Image.open(row['file']) as im:
        return np.asarray(im.convert('RGB')).copy()


def sem_mask(row):
    with Image.open(row['mask_file']) as im:
        return (np.asarray(im.convert('L')) > 0).astype(np.uint8)


def audit_sem():
    df = sem_dataset(True)
    assert df.id.is_unique and df.sha256.is_unique
    for row in df.to_dict('records'):
        assert hashlib.sha256(Path(row['file']).read_bytes()).hexdigest() == row['sha256']
        assert hashlib.sha256(Path(row['mask_file']).read_bytes()).hexdigest() == row['mask_sha256']
        assert sem_image(row).shape[:2] == sem_mask(row).shape == (row['height'], row['width'])
    return dict(images=len(df),main_images=int((df.split!='reference').sum()),
                classes=CLASSES,source='Carinthia-S / CC BY 4.0 / original bytes')


def pattern_case(kind='bridge', shift=(0, 0), gain=1., blur=0, seed=42, size=1024):
    """Generated line patterns, NOT measured SEM/wafer data. Ground truth never feeds detector."""
    if kind not in {'normal','bridge','gap','particle'}:
        raise ValueError('Unknown synthetic defect kind')
    if size < 256 or size % 64:
        raise ValueError('Pattern size must be a multiple of 64 and at least 256')
    rng = np.random.default_rng(seed)
    reference = np.full((size,size),45,np.float32)
    for x in range(32,size,64):
        reference[32:-32,x:x+12]=180
    # Asymmetric fiducials in a dedicated alignment ROI break periodic-line ambiguity.
    cv2.rectangle(reference,(15,12),(46,24),230,-1)
    cv2.rectangle(reference,(170,60),(190,92),230,-1)
    cv2.circle(reference,(218,118),9,15,-1)
    image=reference.copy();mask=np.zeros((size,size),np.uint8)
    # Fixed subpixel-independent geometry: bridge two adjacent vertical traces.
    x,y=96,size//2
    if kind=='bridge':
        image[y:y+5,x+12:x+64]=180;mask[y:y+5,x+12:x+64]=1
    elif kind=='gap':
        image[y:y+5,x:x+12]=45;mask[y:y+5,x:x+12]=1
    elif kind=='particle':
        cv2.circle(image,(x+34,y),3,210,-1);cv2.circle(mask,(x+34,y),3,1,-1)
    image += rng.normal(0,1.5,image.shape).astype(np.float32)
    image=np.clip(image*gain,0,255).astype(np.uint8)
    if blur:
        if blur<1 or blur%2!=1:raise ValueError('Blur kernel must be positive and odd')
        image=cv2.GaussianBlur(image,(blur,blur),0)
    matrix=np.float32([[1,0,shift[0]],[0,1,shift[1]]])
    image=cv2.warpAffine(image,matrix,(size,size),borderValue=45)
    mask=cv2.warpAffine(mask,matrix,(size,size),flags=cv2.INTER_NEAREST,borderValue=0)
    return dict(reference=reference.astype(np.uint8),image=image,mask=mask,kind=kind,
                provenance='SYNTHETIC line pattern; no physical size calibration')


def tiles(shape, tile=256, overlap=32):
    height,width=shape[:2]
    if tile<1 or overlap<0 or overlap>=tile:raise ValueError('Require 0 <= overlap < tile')
    def starts(n):
        if n<=tile:return [0]
        return sorted(set(list(range(0,n-tile+1,tile-overlap))+[n-tile]))
    return [(x,y,min(x+tile,width),min(y+tile,height)) for y in starts(height) for x in starts(width)]


def inspect_pattern(reference,image,threshold=30.,align=True,tile=256,overlap=32):
    if reference.shape!=image.shape or image.ndim!=2 or image.dtype!=np.uint8:
        raise ValueError('Pattern inputs must be matching grayscale uint8 arrays')
    started=perf_counter();h,w=image.shape
    if float(image.std())<1:
        return dict(status='REVIEW',reason='Insufficient image variation',mask=np.zeros_like(image),
                    aligned=image,valid=np.zeros_like(image),boxes=[],shift=[0.,0.],response=0.,elapsed_ms=0.)
    corrected=image.copy();valid=np.ones_like(image);dx=dy=0.;response=1.
    if align:
        # The alignment ROI is fixed by the recipe and never derived from ground truth.
        rh,rw=min(160,h),min(256,w)
        window=cv2.createHanningWindow((rw,rh),cv2.CV_32F)
        (dx,dy),response=cv2.phaseCorrelate(reference[:rh,:rw].astype(np.float32),
                                          image[:rh,:rw].astype(np.float32),window)
        matrix=np.float32([[1,0,-dx],[0,1,-dy]])
        corrected=cv2.warpAffine(image,matrix,(w,h),borderValue=45)
        valid=cv2.warpAffine(valid,matrix,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
    # Brightness offset is estimated robustly; multiplicative gain remains a stressor.
    offset=float(np.median(corrected.astype(np.float32)[valid>0]-reference.astype(np.float32)[valid>0])) if valid.any() else 0.
    score=np.zeros_like(reference,dtype=np.float32)
    for x1,y1,x2,y2 in tiles(image.shape,tile,overlap):
        difference=np.abs(corrected[y1:y2,x1:x2].astype(np.float32)-offset-reference[y1:y2,x1:x2])
        score[y1:y2,x1:x2]=np.maximum(score[y1:y2,x1:x2],difference)
    # Exclude alignment borders. No reflection padding pretending to be observed data.
    valid=cv2.erode(valid,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    mask=((score>=threshold)&(valid>0)).astype(np.uint8)
    status='NG' if mask.any() else 'OK'
    reason='Synthetic difference threshold; reference-coordinate boxes'
    if align and (response<.15 or abs(dx)>w*.1 or abs(dy)>h*.1):
        status='REVIEW';reason='Alignment uncertain or outside teaching limit'
    return dict(status=status,reason=reason,mask=mask,aligned=corrected,valid=valid,
                boxes=boxes_from_mask(mask,min_area=3),shift=[float(dx),float(dy)],
                response=float(response),elapsed_ms=(perf_counter()-started)*1000)


def hog_features(images):
    hog=cv2.HOGDescriptor((128,128),(16,16),(8,8),(8,8),9)
    return np.stack([hog.compute(cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(128,128))).ravel() for im in images])


def class_report(truth,predicted):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
    return dict(accuracy=float(accuracy_score(truth,predicted)),
                balanced_accuracy=float(balanced_accuracy_score(truth,predicted)),
                macro_f1=float(f1_score(truth,predicted,labels=CLASSES,average='macro',zero_division=0)),
                classes=CLASSES,confusion=confusion_matrix(truth,predicted,labels=CLASSES).tolist())


def sem_classify(image, method='resnet'):
    started=perf_counter()
    from .engine import validate_rgb
    validate_rgb(image)
    if float(image.std())<1:
        return dict(status='REVIEW',predicted_class=None,score=None,score_kind='not computed',
                    reason='Insufficient image variation',method=method,elapsed_ms=0.,probabilities={})
    bundle=joblib.load(ROOT/'models/sem_classifiers.joblib')
    if method=='hog':feature=hog_features([image])
    elif method=='resnet':
        from .deep import backbone,embeddings
        feature=embeddings(backbone(),[image])
    elif method=='dino':
        from .deep import DinoFeatures
        feature=DinoFeatures().extract([image])
    else:raise ValueError('Unknown feature method')
    model=bundle[method];probability=model.predict_proba(feature)[0]
    index=int(probability.argmax());label=int(model.classes_[index]);score=float(probability[index])
    # There are no independently verified good products in this teaching set.
    return dict(status='REVIEW',predicted_class=label,score=score,
                score_kind='uncalibrated multiclass score',
                reason='Class 6: no visible defect / capture review' if label==6 else 'Defect category candidate; product disposition requires a recipe',
                method=method,elapsed_ms=(perf_counter()-started)*1000,
                probabilities={str(k):float(v) for k,v in zip(model.classes_,probability)})


def sem_segment(image):
    import torch
    from .deep import TinyUNet,tensor,device_name
    device=device_name();checkpoint=torch.load(ROOT/'models/sem_unet.pt',map_location=device,weights_only=True)
    model=TinyUNet().to(device);model.load_state_dict(checkpoint['state']);model.eval()
    with torch.inference_mode():
        probability=model(tensor([image],checkpoint['input_size']).to(device)).sigmoid()[0,0].cpu().numpy()
    probability=cv2.resize(probability,image.shape[1::-1])
    return probability,(probability>=checkpoint['threshold']).astype(np.uint8)
