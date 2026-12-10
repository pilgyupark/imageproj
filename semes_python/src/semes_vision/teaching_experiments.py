"""Twenty-four small, observable experiments supporting the expanded manuscripts."""
from pathlib import Path
import tempfile

import cv2
import joblib
import numpy as np
import pandas as pd

from .data import ROOT,dataset,read_rgb,read_mask,boxes_from_mask,yolo_labels
from .engine import Inspection,features,metrics,select_threshold
from .simulation import disturb,align_translation,simulate_line


def lesson01():
    table=dataset()
    return table.groupby(['split','label']).size().rename('images').reset_index()


def lesson02():
    original=np.arange(16).reshape(4,4)
    view=original[:2,:2];copied=view.copy();view[:]=-1
    wrong=np.array([250],dtype=np.uint8)+np.uint8(10)
    safe=np.clip(np.array([250],dtype=np.float32)+10,0,255).astype('uint8')
    assert wrong[0]==4 and safe[0]==255 and not np.shares_memory(original,copied)
    return dict(original_after_view_edit=original.tolist(),independent_copy=copied.tolist(),overflow=int(wrong[0]),clipped=int(safe[0]))


def lesson03():
    image=read_rgb(dataset().iloc[0].file)
    def crop(x,y,w,h):
        height,width=image.shape[:2]
        if x<0 or y<0 or w<16 or h<16 or x+w>width or y+h>height:
            raise ValueError('Invalid ROI')
        return image[y:y+h,x:x+w].copy()
    records=[]
    for roi in [(20,30,64,64),(-1,0,32,32),(240,240,64,64)]:
        try:records.append(dict(roi=str(roi),status='READY',shape=str(crop(*roi).shape)))
        except ValueError:records.append(dict(roi=str(roi),status='ERROR',shape='not cropped'))
    return pd.DataFrame(records)


def lesson04():
    image=read_rgb(dataset().iloc[0].file)
    moved=disturb(image,shift_x=12,shift_y=-7)
    restored,estimate=align_translation(image,moved)
    assert abs(estimate['dx']-12)<1 and abs(estimate['dy']+7)<1
    return {**estimate,'known_dx':12,'known_dy':-7,'mean_absolute_pixel_difference':float(np.abs(restored.astype(float)-image).mean())}


def lesson05():
    table=dataset();image=read_rgb(table[table.split=='val'].iloc[0].file)
    model=joblib.load(ROOT/'models/baselines.joblib')['rule']
    rows=[]
    for gain,blur in [(1.,0),(.6,0),(1.4,0),(1.,3),(1.,7)]:
        transformed=disturb(image,gain=gain,blur=blur)
        result,_=model.inspect(transformed)
        rows.append(dict(gain=gain,blur=blur,score=result.score,status=result.status,
                         saturated_fraction=float((transformed>=255).mean())))
    return pd.DataFrame(rows)


def lesson06():
    table=dataset();image=read_rgb(table.iloc[0].file)
    a=features(image);b=features(disturb(image,gain=.6))
    assert a.shape==b.shape and np.isfinite(a).all()
    return dict(dimensions=len(a),dtype=str(a.dtype),l2_change=float(np.linalg.norm(a-b)),
                same_input_reproduced=bool(np.allclose(a,features(image))))


def lesson07():
    y=np.r_[np.zeros(90,dtype=int),np.ones(10,dtype=int)]
    scores=np.r_[np.full(85,.1),np.full(5,.9),np.full(2,.1),np.full(8,.9)]
    result=metrics(y,scores,.5)
    assert (result['TN'],result['FP'],result['FN'],result['TP'])==(85,5,2,8)
    return result


def lesson08():
    image=read_rgb(dataset().iloc[0].file)
    rows=[]
    for name,model in joblib.load(ROOT/'models/baselines.joblib').items():
        result,_=model.inspect(image,'contract_demo')
        rows.append(result.to_dict())
        assert result.frame_id=='contract_demo'
    return pd.DataFrame(rows)[['model','status','score','score_kind','threshold','frame_id']]


def lesson09():
    import torch
    from torch import nn
    device='cuda' if torch.cuda.is_available() else 'cpu'
    layer=nn.Conv2d(3,8,3,padding=1).to(device)
    shape=tuple(layer(torch.zeros(2,3,128,128,device=device)).shape)
    parameters=sum(p.numel() for p in layer.parameters())
    assert shape==(2,8,128,128) and parameters==224
    return dict(input_shape=[2,3,128,128],output_shape=shape,parameters=parameters,device=device,
                linear_head_parameters=512*2+2)


def lesson10():
    import torch
    from torch import nn
    logits=torch.tensor([[1.,2.]],requires_grad=True)
    probability=logits.softmax(1)
    loss=nn.CrossEntropyLoss()(logits,torch.tensor([1]))
    loss.backward()
    assert abs(float(probability[0,1])-.7310586)<1e-5
    return dict(logits=logits.detach().tolist(),probabilities=probability.detach().tolist(),
                loss=float(loss.detach()),gradient=logits.grad.tolist())


def lesson11():
    data=pd.read_csv(ROOT/'outputs/transfer_predictions.csv')
    contract=__import__('json').loads((ROOT/'outputs/deep_metrics.json').read_text(encoding='utf-8'))
    data['prediction']=(data.score>=contract['threshold']).astype(int)
    data['kind']=np.where((data.label==1)&(data.prediction==0),'FN',np.where((data.label==0)&(data.prediction==1),'FP','correct'))
    return data[data.kind!='correct'].reset_index(drop=True)


def lesson12():
    original=np.array([20,40,60,80],dtype=float)
    x1,y1,x2,y2=original
    normalized=np.array([(x1+x2)/512,(y1+y2)/512,(x2-x1)/256,(y2-y1)/256])
    cx,cy,w,h=normalized
    restored=np.array([(cx-w/2)*256,(cy-h/2)*256,(cx+w/2)*256,(cy+h/2)*256])
    np.testing.assert_allclose(original,restored)
    return dict(original=original.tolist(),normalized_cxcywh=normalized.tolist(),restored=restored.tolist())


def box_iou(a,b):
    left,top=max(a[0],b[0]),max(a[1],b[1])
    right,bottom=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,right-left)*max(0,bottom-top)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1]);area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    union=area_a+area_b-intersection
    return intersection/union if union else 0.


def nms_xyxy(boxes,scores,threshold=.5):
    order=np.argsort(scores)[::-1].tolist();keep=[]
    while order:
        chosen=order.pop(0);keep.append(chosen)
        order=[index for index in order if box_iou(boxes[chosen],boxes[index])<=threshold]
    return keep


def lesson13():
    boxes=[[0,0,20,20],[1,1,21,21],[40,40,60,60]];scores=[.9,.8,.7]
    keep=nms_xyxy(boxes,scores)
    assert keep==[0,2] and abs(box_iou([0,0,20,20],[10,0,30,20])-1/3)<1e-9
    return dict(boxes=boxes,scores=scores,kept_indices=keep,IoU_example=1/3)


def lesson14():
    original=np.array([100,50,300,150],dtype=float);scale=.4
    padding=np.array([0,32,0,32]);network=original*scale+padding
    restored=(network-padding)/scale;wrong=network/scale
    np.testing.assert_allclose(original,restored)
    return dict(original=original.tolist(),network=network.tolist(),restored=restored.tolist(),wrong_without_padding_removal=wrong.tolist())


def lesson15():
    from .deep import overlap
    truth=np.zeros(10000,dtype=np.uint8);truth[:100]=1
    prediction=np.zeros(10000,dtype=np.uint8);prediction[:80]=1;prediction[100:140]=1
    empty=np.zeros_like(truth)
    result=overlap(truth,prediction)
    assert abs(result['IoU']-80/140)<1e-9
    return dict(predicted_overlap=result,empty_overlap=overlap(truth,empty),
                empty_pixel_accuracy=float((truth==empty).mean()))


def lesson16():
    from .engine import patch_features
    image=read_rgb(dataset().iloc[0].file)
    patches=patch_features(image)
    distances=np.linalg.norm(np.array([[1.,1.],[4.,6.]])-np.array([1.,2.]),axis=1)
    assert patches.shape==(256,8)
    return dict(patches_shape=patches.shape,normal_train_patch_count=48*256,
                example_distances=distances.tolist(),nearest=float(distances.min()))


def lesson17():
    from .deep import DinoFeatures
    encoder=DinoFeatures()
    image=read_rgb(dataset().iloc[0].file)
    features=encoder.extract([image])
    assert features.shape==(1,384) and np.isfinite(features).all()
    return dict(shape=features.shape,device=encoder.device,finite=bool(np.isfinite(features).all()),
                checksum_first8=features[0,:8].tolist())


def lesson18():
    normal=np.array([[1.,0.],[0.,1.]])
    query=np.array([[1.,1.],[1.,0.]])
    query=query/np.linalg.norm(query,axis=1,keepdims=True)
    distance=1-(query@normal.T).max(1)
    assert np.allclose(distance,[1-1/np.sqrt(2),0])
    return dict(cosine_distance=distance.tolist(),units='feature distance, not probability')


def lesson19():
    data=pd.read_csv(ROOT/'outputs/baseline_predictions.csv')
    data['correct']=(data.status=='NG').astype(int)==data.label
    a=data[data.condition=='original'][['id','model','correct']].rename(columns={'correct':'original_correct'})
    b=data[data.condition=='dark_blur'][['id','model','correct']].rename(columns={'correct':'stress_correct'})
    paired=a.merge(b,on=['id','model'],validate='one_to_one')
    paired['regressed']=paired.original_correct&~paired.stress_correct
    paired['improved']=~paired.original_correct&paired.stress_correct
    return paired.groupby('model')[['regressed','improved']].sum().reset_index()


def lesson20():
    model=joblib.load(ROOT/'models/baselines.joblib')['rule'];rows=[]
    for name,image in [('None',None),('gray',np.zeros((32,32),np.uint8)),
                       ('float',np.zeros((32,32,3),np.float32)),('blank',np.zeros((32,32,3),np.uint8))]:
        result,_=model.inspect(image,name);rows.append(result.to_dict())
    assert [r['status'] for r in rows]==['ERROR','ERROR','ERROR','REVIEW']
    return pd.DataFrame(rows)[['frame_id','status','reason']]


def lesson21():
    image=read_rgb(dataset().iloc[0].file)
    model=joblib.load(ROOT/'models/baselines.joblib')['svm']
    result,_=model.inspect(image,'frame_001')
    saved={'source':'pcb_sample','frame_id':result.frame_id,'result':result.to_dict()}
    assert saved['result']['frame_id']=='frame_001'
    return saved


def lesson22():
    from .storage import record,history
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'demo.sqlite'
        result=Inspection('ERROR',reason='demonstration',frame_id='test_1')
        record(path,result,"quoted'name.png",recipe='test-v1')
        record(path,result,"quoted'name.png",recipe='test-v1')
        table=history(path)
        assert len(table)==2 and (table.status=='ERROR').all()
        return table[['id','frame_id','source','recipe','status']]


def lesson23():
    rows=[]
    for service,capacity in [(20,2),(80,1),(80,2),(80,5)]:
        _,summary=simulate_line(service_ms=service,capacity=capacity,jitter=0)
        assert summary['produced']==summary['processed']+summary['dropped']
        rows.append(dict(service_ms=service,capacity=capacity,**summary))
    return pd.DataFrame(rows)


def lesson24():
    required=['data/visa_pcb1/manifest.csv','models/baseline_contract.json',
              'outputs/baseline_metrics.json','outputs/deep_metrics.json','verification/notebooks.json']
    rows=[dict(evidence=path,exists=(ROOT/path).is_file()) for path in required]
    assert all(row['exists'] for row in rows)
    return pd.DataFrame(rows)


def run_experiment(number):
    number=int(number)
    if not 1<=number<=24:raise ValueError('Lesson must be 1..24')
    return globals()[f'lesson{number:02d}']()
