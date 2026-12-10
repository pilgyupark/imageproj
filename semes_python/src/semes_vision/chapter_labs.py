"""Twelve editable chapter workshops. These are teaching experiments, not production recipes."""
import hashlib
import json
import uuid
import cv2
import numpy as np
import pandas as pd
from . import semiconductor as sem
from .data import ROOT


def chapter01():
    df=sem.sem_dataset(True)
    rows=[]
    for label,group in df.groupby('label'):
        fractions=[float(sem.sem_mask(r).mean()) for r in group.to_dict('records')]
        rows.append(dict(label=int(label),images=len(group),empty_masks=int(sum(v==0 for v in fractions)),
                         median_foreground_fraction=float(np.median(fractions)),
                         role='reference' if int(label) in [2,5] else 'main'))
    main=df[df.split!='reference']
    assert main.id.is_unique and main.sha256.is_unique
    ids={name:set(part.id) for name,part in main.groupby('split')}
    assert not (ids['train']&ids['val'] or ids['train']&ids['test'] or ids['val']&ids['test'])
    # Deliberately duplicated metadata is an audit counterexample; source files stay intact.
    candidate=pd.concat([main,main.iloc[[0]]],ignore_index=True)
    return dict(class_audit=rows,main_images=len(main),duplicate_rows_detected=int(candidate.id.duplicated().sum()),
                lot_independence='Not established by unique IDs or file hashes')


def chapter02():
    image=sem.sem_image(sem.sem_dataset().iloc[0])
    def crop_checked(im,x,y,w,h,copy=True):
        if not all(isinstance(v,int) for v in [x,y,w,h]) or min(x,y)<0 or min(w,h)<1:
            raise ValueError('Invalid ROI specification')
        if x+w>im.shape[1] or y+h>im.shape[0]:raise ValueError('ROI outside image')
        value=im[y:y+h,x:x+w]
        return value.copy() if copy else value
    view=crop_checked(image,10,20,40,30,False)
    clone=crop_checked(image,10,20,40,30,True)
    share_before=np.shares_memory(view,image)
    original_pixel=image[20,10].copy();clone[0,0]=0
    assert np.array_equal(image[20,10],original_pixel)
    rows=[]
    for name,im in [('native',image),('dark',np.clip(image*.3,0,255).astype('uint8')),
                    ('blurred',cv2.GaussianBlur(image,(9,9),0)),('blank',np.zeros_like(image))]:
        gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        rows.append(dict(condition=name,mean=float(gray.mean()),std=float(gray.std()),
                         laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_32F).var()),
                         saturated_fraction=float(((gray==0)|(gray==255)).mean())))
    try:crop_checked(image,470,470,30,30)
    except ValueError:outside='rejected'
    return dict(roi_shape=view.shape,view_shares=bool(share_before),copy_shares=bool(np.shares_memory(clone,image)),
                outside_roi=outside,quality_observations=rows,quality_thresholds='Not calibrated for deployment')


def chapter03():
    from .deep import overlap
    rows=[]
    for kind in ['normal','gap','bridge','particle']:
        case=sem.pattern_case(kind,shift=(5,-3),seed=42)
        for align in [False,True]:
            result=sem.inspect_pattern(case['reference'],case['image'],align=align)
            # Ground truth is transformed only for evaluation in the prediction coordinate system.
            truth=case['mask']
            if align:
                dx,dy=result['shift']
                truth=cv2.warpAffine(truth,np.float32([[1,0,-dx],[0,1,-dy]]),
                                     truth.shape[1::-1],flags=cv2.INTER_NEAREST)
            valid=result['valid']>0;truth=(truth>0)&valid;pred=(result['mask']>0)&valid
            rows.append(dict(kind=kind,alignment=align,status=result['status'],
                             predicted_pixels=int(pred.sum()),truth_pixels=int(truth.sum()),**overlap(truth,pred)))
    return dict(rows=rows,provenance='Synthetic pattern; score evaluated only inside valid observed area')


def chapter04():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    index=pd.read_csv(ROOT/'models/sem_feature_index.csv')
    features=np.load(ROOT/'models/sem_hog_features.npy')
    train=(index.split=='train').to_numpy();val=(index.split=='val').to_numpy()
    rows=[]
    for c in [.01,.1,1.,10.]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,random_state=42))
        model.fit(features[train],index.label[train])
        a=sem.class_report(index.label[train],model.predict(features[train]))
        b=sem.class_report(index.label[val],model.predict(features[val]))
        rows.append(dict(C=c,train_macro_f1=a['macro_f1'],validation_macro_f1=b['macro_f1'],
                         coefficient_norm=float(np.linalg.norm(model[-1].coef_))))
    return dict(candidates=rows,feature_dimension=int(features.shape[1]),
                selection='Choose on validation; this workshop never reads test predictions')


def chapter05():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    index=pd.read_csv(ROOT/'models/sem_feature_index.csv')
    features=np.load(ROOT/'models/sem_resnet_features.npy')
    valid=np.flatnonzero(index.split.to_numpy()=='val');rows=[]
    for per_class in [4,8,16,24]:
        selected=[]
        for label in sem.CLASSES:
            positions=np.flatnonzero((index.split.to_numpy()=='train')&(index.label.to_numpy()==label))
            selected.extend(positions[:per_class])
        selected=np.array(selected)
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42))
        model.fit(features[selected],index.iloc[selected].label)
        train_report=sem.class_report(index.iloc[selected].label,model.predict(features[selected]))
        val_report=sem.class_report(index.iloc[valid].label,model.predict(features[valid]))
        rows.append(dict(train_per_class=per_class,train_images=len(selected),
                         train_macro_f1=train_report['macro_f1'],validation_macro_f1=val_report['macro_f1']))
    return dict(learning_curve=rows,backbone='Frozen ResNet18; cached features unchanged',
                warning='One deterministic subset sequence, not a repeated sampling confidence interval')


def chapter06():
    from .deep import overlap
    df=sem.sem_dataset();rows=[]
    for label,group in df[df.split=='val'].groupby('label'):
        # Select a small visible foreground to expose resize sensitivity without using test.
        selected=sorted(group.to_dict('records'),key=lambda r:int(sem.sem_mask(r).sum()))[0]
        mask=sem.sem_mask(selected)
        for size in [64,128,224]:
            small=cv2.resize(mask,(size,size),interpolation=cv2.INTER_NEAREST)
            restored=cv2.resize(small,mask.shape[1::-1],interpolation=cv2.INTER_NEAREST)
            rows.append(dict(id=selected['id'],label=int(label),input_size=size,
                             native_pixels=int(mask.sum()),small_pixels=int(small.sum()),
                             roundtrip_iou=overlap(mask,restored)['IoU']))
    coverage=np.zeros((483,619),np.uint8)
    for x1,y1,x2,y2 in sem.tiles(coverage.shape,256,32):coverage[y1:y2,x1:x2]+=1
    assert coverage.min()>0
    return dict(label_roundtrip=rows,non_divisible_shape=coverage.shape,uncovered_pixels=int((coverage==0).sum()),
                meaning='Label transform sensitivity and coordinate coverage, not model accuracy')


def chapter07():
    import torch
    from .deep import TinyUNet,tensor,device_name,overlap
    device=device_name();checkpoint=torch.load(ROOT/'models/sem_unet.pt',map_location=device,weights_only=True)
    model=TinyUNet().to(device);model.load_state_dict(checkpoint['state']);model.eval()
    rows=sem.sem_dataset().query("split == 'val'").to_dict('records')
    probabilities=[];masks=[]
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            part=rows[start:start+8];images=[sem.sem_image(r) for r in part]
            predicted=model(tensor(images,checkpoint['input_size']).to(device)).sigmoid()[:,0].cpu().numpy()
            for row,p in zip(part,predicted):
                mask=sem.sem_mask(row);masks.append(mask);probabilities.append(cv2.resize(p,mask.shape[1::-1]))
    results=[]
    for threshold in [.1,.3,.5,.7,.9]:
        predicted=[p>=threshold for p in probabilities]
        all_iou=[overlap(m,p)['IoU'] for m,p in zip(masks,predicted)]
        foreground=[overlap(m,p)['Dice'] for m,p in zip(masks,predicted) if m.any()]
        false_positive=sum(not m.any() and p.any() for m,p in zip(masks,predicted))
        results.append(dict(threshold=threshold,validation_all_iou=float(np.mean(all_iou)),
                            validation_foreground_dice=float(np.mean(foreground)),
                            empty_truth_false_positive_images=int(false_positive)))
    return dict(validation_sweep=results,images=len(rows),weights='Fixed packaged SEM checkpoint',
                caveat='Candidate policy study; does not change packaged model or run a new final test')


def chapter08():
    index=pd.read_csv(ROOT/'models/sem_feature_index.csv');rows=[]
    refs=np.flatnonzero(index.split.to_numpy()=='train');queries=np.flatnonzero(index.split.to_numpy()=='val')
    for method in ['resnet','dino']:
        feature=np.load(ROOT/f'models/sem_{method}_features.npy')
        normalized=feature/np.maximum(np.linalg.norm(feature,axis=1,keepdims=True),1e-8)
        distance=1-normalized[queries]@normalized[refs].T
        order=np.argsort(distance,axis=1);pred=index.label.to_numpy()[refs[order[:,0]]]
        truth=index.label.to_numpy()[queries]
        report=sem.class_report(truth,pred)
        top3=[truth[i] in index.label.to_numpy()[refs[order[i,:3]]] for i in range(len(queries))]
        rows.append(dict(method=method,feature_dimension=int(feature.shape[1]),
                         validation_nearest_macro_f1=report['macro_f1'],validation_top3_hit_rate=float(np.mean(top3)),
                         references=len(refs),queries=len(queries)))
    return dict(retrieval=rows,reference_kind='Labeled train defect examples',
                top3_definition='At least one same-label reference among 3; not calibrated confidence')


def chapter09():
    from .deep import DinoFeatures
    index=pd.read_csv(ROOT/'models/sem_feature_index.csv')
    chosen=index[index.split=='val'].head(2)
    df=sem.sem_dataset().set_index('id')
    images=[sem.sem_image(df.loc[identifier]) for identifier in chosen.id]
    extractor=DinoFeatures();actual=extractor.extract(images)
    saved=np.load(ROOT/'models/sem_dino_features.npy')[chosen.index]
    maximum_error=float(np.abs(actual-saved).max())
    assert np.allclose(actual,saved,rtol=3e-4,atol=3e-4)
    memory=[dict(batch=n,input_tensor_MiB=n*3*224*224*4/1024**2) for n in [1,2,4,8]]
    return dict(device=extractor.device,actual_shape=actual.shape,maximum_feature_error=maximum_error,
                input_tensor_memory=memory,memory_scope='Only FP32 NCHW 224 input; excludes weights/activations/workspace')


def chapter10():
    image=sem.sem_image(sem.sem_dataset().query("split == 'val'").iloc[0])
    candidates={'none':None,'grayscale':image[:,:,0],'float32':image.astype('float32'),
                'too_small':image[:8,:8],'blank':np.zeros_like(image),'valid_sem':image}
    rows=[]
    for name,value in candidates.items():
        try:
            result=sem.sem_classify(value,'hog')
            rows.append(dict(case=name,status=result['status'],predicted_class=result['predicted_class'],reason=result['reason']))
        except ValueError as error:
            rows.append(dict(case=name,status='ERROR',predicted_class=None,reason=str(error)))
    expected=['ERROR','ERROR','ERROR','ERROR','REVIEW','REVIEW']
    assert [r['status'] for r in rows]==expected
    return dict(fault_matrix=rows,interpretation='Execution validity and capture review are separate from product disposition')


def chapter11():
    from .engine import Inspection
    from .storage import record,history
    row=sem.sem_dataset().query("split == 'val'").iloc[0]
    output=sem.sem_classify(sem.sem_image(row),'hog');run=uuid.uuid4().hex
    model_sha=hashlib.sha256((ROOT/'models/sem_classifiers.joblib').read_bytes()).hexdigest()
    result=Inspection(status=output['status'],score=output['score'],reason=f"class={output['predicted_class']}; "+output['reason'],
                      model='SEM HOG',frame_id=run,score_kind=output['score_kind'])
    database=ROOT/'outputs/chapter11_receipts.sqlite'
    record(database,result,row.id,recipe='chapter11_candidate_v1',image_sha=row.sha256)
    saved=history(database).query('frame_id == @run').iloc[0]
    assert saved.image_sha==row.sha256 and saved.status=='REVIEW'
    # No new source or model is created by relabeling a receipt filename.
    return dict(source_id=row.id,source_sha256=row.sha256,model_sha256=model_sha,
                matched_run_id=True,database_status=saved.status,predicted_class=output['predicted_class'],
                recipe='chapter11_candidate_v1',source_file_preserved=True)


def chapter12():
    from .simulation import simulate_line
    rows=[]
    for service in [20,80]:
        for capacity in [1,2,8]:
            events,summary=simulate_line(count=100,takt_ms=50,service_ms=service,capacity=capacity,
                                         deadline_ms=150,jitter=0.,fault_rate=0.,seed=42)
            assert summary['produced']==summary['processed']+summary['dropped']
            assert events.frame_id.is_unique and len(events)==100
            rows.append(dict(service_ms=service,capacity=capacity,**summary))
    return dict(line_comparison=rows,assumptions='One active job, latest waiting-frame drop, no jitter or faults',
                not_equipment_benchmark=True)


def run_chapter(number):
    if not isinstance(number,int) or not 1<=number<=12:raise ValueError('Chapter must be 1..12')
    return globals()[f'chapter{number:02d}']()
