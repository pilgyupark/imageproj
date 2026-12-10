from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def dataset():
    base = ROOT / 'data/visa_pcb1'
    manifest = base / 'manifest.csv'
    if not manifest.exists():
        raise FileNotFoundError('먼저 scripts/fetch_visa.py를 실행하세요.')
    table = pd.read_csv(manifest).fillna('')
    table['file'] = table.path.map(lambda p: str(base / p))
    table['mask_file'] = table['mask'].map(lambda p: str(base / p) if p else '')
    return table


def read_rgb(path, size=None):
    with Image.open(path) as image:
        image = image.convert('RGB')
        if size:
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image).copy()


def read_mask(row, size=256):
    if not row['mask_file']:
        return np.zeros((size, size), dtype=np.uint8)
    with Image.open(row['mask_file']) as image:
        return (np.asarray(image.convert('L').resize((size, size), Image.Resampling.NEAREST)) > 0).astype('uint8')


def audit_data(table, hashes=True):
    errors = []
    if table.id.duplicated().any() or table.sha256.duplicated().any():
        errors.append('Duplicate identities or image hashes')
    if set(table.split) != {'train', 'val', 'test'}:
        errors.append('Missing split')
    for row in table.to_dict('records'):
        path = Path(row['file'])
        if not path.exists():
            errors.append('Missing image: ' + str(path))
            continue
        if hashes and hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            errors.append('Hash mismatch: ' + str(path))
        image = read_rgb(path)
        if image.shape != (256, 256, 3):
            errors.append('Unexpected image shape: ' + str(path))
        if row['label'] and not row['mask_file']:
            errors.append('Missing defect mask')
        elif row['label'] and not read_mask(row).any():
            errors.append('Empty defect mask: ' + row['id'])
    if errors:
        raise ValueError('\n'.join(errors))
    return {'images': len(table), 'splits': table.groupby(['split', 'label']).size().to_dict(), 'errors': 0}


def boxes_from_mask(mask, min_area=3):
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype('uint8'), 8)
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, area in stats[1:]
            if area >= min_area]


def yolo_labels(row):
    mask = read_mask(row)
    height, width = mask.shape
    return [[0, (x1+x2)/2/width, (y1+y2)/2/height, (x2-x1)/width, (y2-y1)/height]
            for x1, y1, x2, y2 in boxes_from_mask(mask)]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
