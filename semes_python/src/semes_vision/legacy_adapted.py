"""Functions reused verbatim from existing operations_lab.py; source recorded in verification/reuse.json."""
import cv2
import numpy as np
import pandas as pd

def image_diagnostics(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    blurred=cv2.GaussianBlur(gray,(5,5),0)
    otsu,binary=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    adaptive=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,5)
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    overlay=rgb.copy();cv2.drawContours(overlay,contours,-1,(255,0,0),1)
    sx=cv2.Sobel(blurred,cv2.CV_32F,1,0);sy=cv2.Sobel(blurred,cv2.CV_32F,0,1)
    panels=[('RGB original',rgb),('BGR shown as RGB: wrong',rgb[:,:,::-1]),('Gray',gray),
        ('Gaussian 5x5',blurred),('Median 5',cv2.medianBlur(gray,5)),
        ('Sobel magnitude',cv2.magnitude(sx,sy)),('Canny 50/150',cv2.Canny(blurred,50,150)),
        (f'Otsu {otsu:.0f}',binary),('Adaptive 31/5',adaptive),
        ('Opening 3x3',cv2.morphologyEx(adaptive,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))),
        ('Brightness contours: not defects',overlay),
        ('FFT log magnitude',np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray)))))]
    return panels,gray,otsu

def binary_metrics(labels,scores,threshold,fn_cost=3,fp_cost=1):
    y=np.asarray(labels,dtype=int);scores=np.asarray(scores,dtype=float)
    if not len(y) or y.shape!=scores.shape or not np.isfinite(scores).all() or not set(y)<= {0,1}:
        raise ValueError('0/1 라벨과 같은 길이의 유한 점수가 필요합니다.')
    p=(scores>=threshold).astype(int)
    tp=int(((y==1)&(p==1)).sum());tn=int(((y==0)&(p==0)).sum())
    fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum())
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,accuracy=(tp+tn)/len(y),
                recall=tp/max(tp+fn,1),precision=tp/max(tp+fp,1),cost=fn_cost*fn+fp_cost*fp)

def choose_cost_threshold(validation,fn_cost=3,fp_cost=1):
    if fn_cost<=0 or fp_cost<=0:raise ValueError('비용은 양수여야 합니다.')
    if set(validation.label)!={0,1}:raise ValueError('정상·불량 검증 자료가 모두 필요합니다.')
    values=np.unique(validation.score.to_numpy(dtype=float))
    cuts=np.r_[np.nextafter(values[0],-np.inf),(values[:-1]+values[1:])/2,np.nextafter(values[-1],np.inf)]
    rows=[dict(threshold=float(c),**binary_metrics(validation.label,validation.score,c,fn_cost,fp_cost)) for c in cuts]
    table=pd.DataFrame(rows).sort_values(['cost','FN','FP','threshold'],kind='stable').reset_index(drop=True)
    return float(table.iloc[0].threshold),table
