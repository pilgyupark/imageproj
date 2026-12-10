"""Deterministic acquisition stress and discrete-event inspection line simulator."""
from collections import deque
import cv2
import numpy as np
import pandas as pd

from .engine import validate_rgb


def disturb(image, gain=1., blur=0, shift_x=0, shift_y=0, noise=0., seed=42):
    image = validate_rgb(image)
    rng = np.random.default_rng(seed)
    x = np.clip(image.astype('float32')*gain + rng.normal(0, noise, image.shape), 0, 255).astype('uint8')
    if blur:
        if blur < 1 or blur % 2 == 0:
            raise ValueError('Blur must be zero or a positive odd integer')
        x = cv2.GaussianBlur(x, (blur,blur), 0)
    if shift_x or shift_y:
        x = cv2.warpAffine(x, np.float32([[1,0,shift_x],[0,1,shift_y]]), image.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    return x


def align_translation(reference, image):
    validate_rgb(reference); validate_rgb(image)
    if reference.shape != image.shape:
        raise ValueError('Matching reference and image shape required')
    a = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype('float32')
    b = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype('float32')
    (dx,dy), response = cv2.phaseCorrelate(a,b)
    aligned = cv2.warpAffine(image, np.float32([[1,0,-dx],[0,1,-dy]]), image.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    return aligned, {'dx': dx, 'dy': dy, 'response': response, 'units': 'pixels; uncalibrated'}


def simulate_line(count=100, takt_ms=50., service_ms=80., capacity=2, deadline_ms=150., jitter=.1, fault_rate=0., seed=42):
    """Latest-frame bounded queue. All times are assumptions, not equipment measurements."""
    if count < 1 or takt_ms <= 0 or service_ms <= 0 or capacity < 1 or deadline_ms <= 0 or not 0 <= fault_rate <= 1 or not 0 <= jitter < 1:
        raise ValueError('Invalid line configuration')
    rng = np.random.default_rng(seed)
    waiting, rows = deque(), []
    active = None
    finish = float('inf')
    for i in range(count):
        arrival = i*takt_ms
        while active is not None and finish <= arrival:
            idx, received, started = active
            elapsed = finish-received
            status = 'ERROR' if rng.random() < fault_rate else 'REVIEW' if elapsed > deadline_ms else 'DONE'
            rows.append(dict(frame_id=idx, arrival_ms=received, start_ms=started, end_ms=finish,
                             latency_ms=elapsed, queue_ms=started-received, status=status))
            if waiting:
                idx, received = waiting.popleft()
                started = finish
                active = (idx, received, started)
                finish = started+service_ms*rng.uniform(1-jitter,1+jitter)
            else:
                active, finish = None, float('inf')
        if active is None:
            active = (i, arrival, arrival)
            finish = arrival+service_ms*rng.uniform(1-jitter,1+jitter)
        else:
            if len(waiting) >= capacity:
                idx, received = waiting.popleft()
                rows.append(dict(frame_id=idx, arrival_ms=received, start_ms=np.nan, end_ms=arrival,
                                 latency_ms=np.nan, queue_ms=np.nan, status='DROPPED'))
            waiting.append((i, arrival))
    while active is not None:
        idx, received, started = active
        elapsed = finish-received
        status = 'ERROR' if rng.random() < fault_rate else 'REVIEW' if elapsed > deadline_ms else 'DONE'
        rows.append(dict(frame_id=idx, arrival_ms=received, start_ms=started, end_ms=finish,
                         latency_ms=elapsed, queue_ms=started-received, status=status))
        if waiting:
            idx, received = waiting.popleft()
            started = finish
            active = (idx, received, started)
            finish = started+service_ms*rng.uniform(1-jitter,1+jitter)
        else:
            active = None
    table = pd.DataFrame(rows).sort_values('frame_id').reset_index(drop=True)
    processed = table[table.status != 'DROPPED']
    summary = dict(produced=count, processed=len(processed), dropped=int((table.status=='DROPPED').sum()),
                   deadline_reviews=int((table.status=='REVIEW').sum()), errors=int((table.status=='ERROR').sum()),
                   p95_latency_ms=float(processed.latency_ms.quantile(.95)),
                   throughput_per_second=float(len(processed)/(table.end_ms.max()/1000)),
                   simulated=True)
    return table, summary
