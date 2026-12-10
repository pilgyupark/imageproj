"""24 reproducible experiments used by the semiconductor course notebooks."""
import json
import hashlib
from functools import lru_cache
import cv2
import joblib
import numpy as np
import pandas as pd
from .data import ROOT,boxes_from_mask
from .semiconductor import (sem_dataset,sem_image,sem_mask,audit_sem,pattern_case,inspect_pattern,
                            tiles,hog_features,sem_classify,sem_segment,CLASSES)


def model_report():
    return json.loads((ROOT/'verification/semiconductor_models.json').read_text(encoding='utf-8'))


def run_sem_experiment(number):
    df=sem_dataset();row=df[df.split=='test'].iloc[0];image=sem_image(row);mask=sem_mask(row)
    if number==1:return audit_sem()
    if number==2:
        roi=image[100:228,100:228];assert np.shares_memory(roi,image)
        return dict(native_shape=image.shape,roi_shape=roi.shape,shares_memory=True,copy_shares_memory=np.shares_memory(roi.copy(),image))
    if number==3:
        part=df[df.label==6]
        return dict(class6_images=len(part),empty_masks=sum(not sem_mask(r).any() for r in part.to_dict('records')),
                    correct_interpretation='No visible defect; capture review, not verified product OK')
    if number==4:
        case=pattern_case('bridge',shift=(5,-3));raw=inspect_pattern(case['reference'],case['image'],align=False)
        aligned=inspect_pattern(case['reference'],case['image'],align=True)
        return dict(raw_pixels=int(raw['mask'].sum()),aligned_pixels=int(aligned['mask'].sum()),
                    estimate=aligned['shift'],response=aligned['response'],boxes=aligned['boxes'],synthetic=True)
    if number==5:
        out=[]
        for gain in [.6,1.,1.4]:
            case=pattern_case('gap',gain=gain);result=inspect_pattern(case['reference'],case['image'])
            out.append(dict(gain=gain,predicted_pixels=int(result['mask'].sum()),status=result['status']))
        return out
    if number==6:return dict(feature_shape=hog_features([image]).shape,metrics=model_report()['classifiers']['hog'])
    if number==7:
        source=json.loads((ROOT/'data/carinthia_s/source.json').read_text(encoding='utf-8'))
        counts=source['original_distribution'];majority=max(counts.values())/sum(counts.values())
        return dict(original_distribution=counts,majority_accuracy=majority,
                    balanced_test_distribution=df[df.split=='test'].label.value_counts().to_dict(),
                    warning='Balanced teaching subset does not estimate production prevalence')
    if number==8:return dict(classifier_output=sem_classify(image,'hog'),required=['source_sha256','recipe','model','task','status','score_kind'])
    if number==9:
        from .deep import tensor
        return dict(native_shape=image.shape,model_tensor=tuple(tensor([image],128).shape),
                    minimum_feature_example='4 native pixels become ~1.07 pixels at size 128')
    if number==10:
        models=joblib.load(ROOT/'models/sem_classifiers.joblib')
        classifier=models['resnet'][-1]
        return dict(classes=classifier.classes_.tolist(),head_weights=classifier.coef_.shape,
                    feature_source='Frozen ImageNet ResNet18',selection='C chosen on validation macro-F1')
    if number==11:return pd.read_csv(ROOT/'verification/sem_class_predictions.csv').query('truth != predicted').to_dict('records')
    if number==12:return dict(truth_boxes=boxes_from_mask(mask),truth_pixels=int(mask.sum()),
                             statement='Ground truth converted to boxes, not detector predictions')
    if number==13:
        from .deep import overlap
        probability,predicted=sem_segment(image)
        return dict(predicted_boxes=boxes_from_mask(predicted),truth_boxes=boxes_from_mask(mask),
                    **overlap(mask,predicted),maximum_score=float(probability.max()))
    if number==14:
        coverage=np.zeros((480,480),np.uint8);coordinates=tiles(coverage.shape,256,32)
        for x1,y1,x2,y2 in coordinates:coverage[y1:y2,x1:x2]+=1
        assert coverage.min()>=1
        return dict(coordinates=coordinates,covered_pixels=int((coverage>0).sum()),native_pixels=480*480,
                    statement='Coverage verifies coordinates, not trained model accuracy')
    if number==15:return model_report()['segmentation']
    if number in [16,17,18]:
        method='resnet' if number==16 else 'dino'
        feature=np.load(ROOT/f'models/sem_{method}_features.npy')
        index=pd.read_csv(ROOT/'models/sem_feature_index.csv')
        train_index=np.flatnonzero(index.split.to_numpy()=='train');query_index=np.flatnonzero(index.split.to_numpy()=='test')[0]
        normalized=feature/np.maximum(np.linalg.norm(feature,axis=1,keepdims=True),1e-8)
        distance=1-normalized[train_index]@normalized[query_index]
        nearest=train_index[np.argsort(distance)[:5]]
        return dict(method=method,feature_dimension=feature.shape[1],query=index.iloc[query_index].to_dict(),
                    nearest=index.iloc[nearest].to_dict('records'),distances=np.sort(distance)[:5].tolist(),
                    reference_kind='Labeled defect examples from train; not normal-only anomaly memory')
    if number==19:
        out=[]
        for blur in [0,3,9]:
            changed=cv2.GaussianBlur(image,(blur,blur),0) if blur else image
            result=sem_classify(changed,'hog')
            out.append(dict(source=row.id,blur=blur,predicted=result['predicted_class'],score=result['score']))
        return out
    if number==20:
        case=pattern_case();blank=np.zeros_like(case['image'])
        result=inspect_pattern(case['reference'],blank)
        assert result['status']=='REVIEW'
        try:inspect_pattern(case['reference'],blank.astype(np.float32))
        except ValueError:error='ERROR / ValueError'
        else:raise AssertionError('Invalid dtype accepted')
        return dict(blank=result['status'],wrong_dtype=error)
    if number==21:
        result=sem_classify(image,'hog');result.update(source_id=row.id,source_sha256=row.sha256,recipe='sem_category_v1')
        assert result['status']=='REVIEW'
        return result
    if number==22:
        from .engine import Inspection
        from .storage import record,history
        result=Inspection(status='REVIEW',score=.5,reason='SEM category is not product disposition',model='SEM teaching',
                          frame_id='sem_notebook_demo',score_kind='uncalibrated multiclass score')
        database=ROOT/'outputs/sem_notebook.sqlite'
        inserted=record(database,result,row.id,recipe='sem_category_v1',image_sha=row.sha256)
        assert history(database).iloc[0].image_sha==row.sha256
        return dict(inserted=inserted,source_sha256=row.sha256,status='REVIEW')
    if number==23:
        from .simulation import simulate_line
        result=[]
        for service in [20,80]:
            events,summary=simulate_line(count=100,takt_ms=50,service_ms=service,capacity=2,deadline_ms=150)
            assert summary['produced']==summary['processed']+summary['dropped']
            result.append(dict(service_ms=service,**summary))
        return result
    if number==24:
        report=model_report()
        return dict(deliverables=['data audit','validation-selected recipe','fixed test metrics','error cases','paired stress','source-linked history'],
                    actual_device=report['device'],main_images=report['audit']['main_images'],
                    limits=['Small image-level split, no lot independence','No verified product-good class',
                            'Synthetic pattern scores are not production SEM inspection scores'])
    raise ValueError('Period must be 1..24')
