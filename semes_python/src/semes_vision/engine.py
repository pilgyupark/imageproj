from dataclasses import dataclass, field, asdict
from time import perf_counter

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def validate_rgb(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16:
        raise ValueError('Expected RGB uint8 HWC image, minimum 16x16')
    return image


def metrics(y, scores, threshold, fn_cost=10., fp_cost=1.):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Nonempty finite scores matching labels required')
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                recall=float(tp/(tp+fn)) if tp+fn else None,
                precision=float(tp/(tp+fp)) if tp+fp else None,
                false_positive_rate=float(fp/(fp+tn)) if fp+tn else None,
                accuracy=float((tp+tn)/len(y)), cost=float(fn*fn_cost+fp*fp_cost),
                AUROC=float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None)


def select_threshold(y, scores, fn_cost=10., fp_cost=1.):
    """Validation-only minimization; ties prefer fewer false positives."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError('Finite validation scores required')
    candidates = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores), np.nextafter(scores.max(), np.inf)]
    result = [(float(t), metrics(y, scores, t, fn_cost, fp_cost)) for t in candidates]
    return min(result, key=lambda x: (x[1]['cost'], x[1]['FP'], -x[0]))[0]


@dataclass
class Inspection:
    status: str
    score: float | None = None
    reason: str = ''
    model: str = ''
    threshold: float | None = None
    boxes: list = field(default_factory=list)
    elapsed_ms: float = 0.
    frame_id: str = ''
    score_kind: str = ''

    def to_dict(self):
        return asdict(self)


class Inspector:
    threshold = None
    name = ''
    score_kind = ''

    def inspect(self, image, frame_id='', threshold=None):
        start = perf_counter()
        try:
            validate_rgb(image)
            limit = self.threshold if threshold is None else float(threshold)
            if limit is None or not np.isfinite(limit):
                raise ValueError('Validated finite threshold required')
            score, amap = self.score_map(image)
            if not np.isfinite(score):
                raise ValueError('Nonfinite model score')
            # A missing/blank input must never be certified as OK.
            if float(image.std()) < 1.:
                return Inspection('REVIEW', float(score), 'LOW_INFORMATION_INPUT', self.name, limit,
                                  elapsed_ms=(perf_counter()-start)*1000, frame_id=frame_id, score_kind=self.score_kind), amap
            status = 'NG' if score >= limit else 'OK'
            boxes = []
            if amap is not None and status == 'NG':
                from .data import boxes_from_mask
                # Visualization threshold only; not a calibrated segmentation probability.
                cutoff = max(float(np.quantile(amap, .98)), float(amap.max()) * .5)
                boxes = boxes_from_mask(amap >= cutoff)
            return Inspection(status, float(score), '', self.name, limit, boxes,
                              (perf_counter()-start)*1000, frame_id, self.score_kind), amap
        except Exception as exc:
            return Inspection('ERROR', reason=f'{type(exc).__name__}: {exc}', model=self.name,
                              elapsed_ms=(perf_counter()-start)*1000, frame_id=frame_id), None


class RuleInspector(Inspector):
    name = 'Golden difference'
    score_kind = 'p99 standardized pixel difference (not probability)'

    def fit(self, images):
        stack = np.stack([cv2.resize(validate_rgb(im), (128, 128)).astype('float32')/255 for im in images])
        self.mean = stack.mean(0)
        self.std = np.maximum(stack.std(0), .04)
        return self

    def score_map(self, image):
        x = cv2.resize(validate_rgb(image), (128, 128)).astype('float32')/255
        amap = (np.abs(x-self.mean)/self.std).mean(2)
        return float(np.quantile(amap, .99)), cv2.resize(amap, image.shape[1::-1])


def features(image):
    im = cv2.resize(validate_rgb(image), (64, 64))
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9).compute(gray).ravel()
    hist = np.concatenate([np.histogram(im[..., k], bins=16, range=(0, 256), density=True)[0] for k in range(3)])
    return np.r_[hog, hist].astype('float32')


class MLInspector(Inspector):
    name = 'HOG SVM'
    score_kind = 'SVM calibrated class score (not guaranteed probability)'

    def fit(self, images, labels):
        self.pipeline = make_pipeline(StandardScaler(), SVC(C=1., probability=True, class_weight='balanced', random_state=42))
        self.pipeline.fit(np.stack([features(im) for im in images]), labels)
        return self

    def score_map(self, image):
        return float(self.pipeline.predict_proba(features(image)[None])[0, 1]), None


def patch_features(image):
    image = cv2.resize(validate_rgb(image), (128, 128)).astype('float32')/255
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gy, gx = np.gradient(gray)
    result = []
    for y in range(0, 128, 8):
        for x in range(0, 128, 8):
            p = image[y:y+8, x:x+8]
            result.append(np.r_[p.mean((0,1)), p.std((0,1)), np.abs(gx[y:y+8,x:x+8]).mean(), np.abs(gy[y:y+8,x:x+8]).mean()])
    return np.asarray(result, dtype='float32')


class MemoryInspector(Inspector):
    name = 'Normal patch memory'
    score_kind = 'p99 nearest normal patch distance (not probability)'

    def fit(self, images, limit=512):
        bank = np.concatenate([patch_features(im) for im in images])
        rng = np.random.default_rng(42)
        self.scaler = StandardScaler().fit(bank)
        bank = self.scaler.transform(bank)
        self.bank = bank[rng.choice(len(bank), min(limit, len(bank)), replace=False)]
        self.nn = NearestNeighbors(n_neighbors=1).fit(self.bank)
        return self

    def score_map(self, image):
        patches = self.scaler.transform(patch_features(image))
        distance = self.nn.kneighbors(patches)[0][:, 0]
        return float(np.quantile(distance, .99)), cv2.resize(distance.reshape(16,16), image.shape[1::-1])


def overlay(image, result, amap=None):
    view = validate_rgb(image).copy()
    if amap is not None:
        scaled = np.uint8(np.clip(amap / max(float(amap.max()), 1e-6), 0, 1)*255)
        heat = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        view = cv2.addWeighted(view, .65, heat, .35, 0)
    for x1,y1,x2,y2 in result.boxes:
        cv2.rectangle(view, (x1,y1), (x2-1,y2-1), (255,80,60), 2)
    return view
