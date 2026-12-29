"""Penghitung orang CCTV. Kelas kanonik: 0 = person, 1 = head."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

PERSON, HEAD = 0, 1


def merge_person_boxes(boxes_a, scores_a, boxes_b, scores_b, iou_thr=0.65, iom_thr=0.80):
    """Gabungkan kotak person dua model tanpa hitung ganda (IoU, atau IoM dengan puncak kepala sejajar)."""
    boxes = np.array(list(boxes_a) + list(boxes_b), dtype=float).reshape(-1, 4)
    scores = np.array(list(scores_a) + list(scores_b), dtype=float)
    keep = []
    for i in np.argsort(-scores, kind='stable'):
        x1, y1, x2, y2 = boxes[i]
        k = boxes[keep]
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        k_area = np.maximum((k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1]), 1e-6)
        inter = (np.clip(np.minimum(x2, k[:, 2]) - np.maximum(x1, k[:, 0]), 0, None)
                 * np.clip(np.minimum(y2, k[:, 3]) - np.maximum(y1, k[:, 1]), 0, None))
        same_top = np.abs(y1 - k[:, 1]) <= 0.12 * np.maximum(y2 - y1, k[:, 3] - k[:, 1])
        dup = (inter / (area + k_area - inter) >= iou_thr) | ((inter / np.minimum(area, k_area) >= iom_thr) & same_top)
        if not dup.any():
            keep.append(i)
    return [tuple(boxes[i]) for i in keep], [float(scores[i]) for i in keep]


def deteksi_dan_hitung_orang(person_boxes, head_boxes):
    """Pencocokan 1-ke-1 person-head (Hungarian). Head tanpa pasangan dihitung 1 orang."""
    n_h, n_p = len(head_boxes), len(person_boxes)
    matched = []
    if n_h and n_p:
        INF = 1e6
        cost = np.full((n_h, n_p), INF)
        for hi, (hx1, hy1, hx2, hy2) in enumerate(head_boxes):
            hw, hh = hx2 - hx1, hy2 - hy1
            h_area = max(hw * hh, 1e-6)
            hcx, hcy = (hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0
            for pi, (px1, py1, px2, py2) in enumerate(person_boxes):
                pw, ph = px2 - px1, py2 - py1
                ioa = max(0.0, min(px2, hx2) - max(px1, hx1)) * max(0.0, min(py2, hy2) - max(py1, hy1)) / h_area
                rel_y = (hcy - py1) / max(ph, 1e-6)
                rel_x = abs(hcx - (px1 + px2) / 2.0) / max(pw / 2.0, 1e-6)
                valid_y = (-0.05 <= rel_y <= 0.45) or (ioa >= 0.75 and (hh >= 0.50 * ph or -0.05 <= rel_y <= 0.55))
                valid_scale = 0.20 * pw <= hw <= 1.25 * pw and 0.08 * ph <= hh <= 1.25 * ph
                if ioa >= 0.45 and valid_y and rel_x <= 0.92 and valid_scale:
                    cost[hi, pi] = ((1.0 - ioa) * 1.5 + abs(rel_y - 0.12) + 0.3 * rel_x
                                    + 0.6 * abs(hw / max(pw, 1e-6) - 0.42))
        matched = [(int(pi), int(hi)) for hi, pi in zip(*linear_sum_assignment(cost)) if cost[hi, pi] < INF]
    matched_h = {hi for _, hi in matched}
    unmatched = [i for i in range(n_h) if i not in matched_h]
    return {'total': n_p + len(unmatched),
            'body_boxes': list(person_boxes),
            'occluded_heads': [head_boxes[i] for i in unmatched],
            'unmatched_head_indices': unmatched,
            'matched_pairs': matched}


def count_people(pred, conf_p, conf_h=None, conf_coco=None, coco_pred=None):
    """pred = (xyxy, conf, cls kanonik). conf_h=None berarti person saja; coco_pred mengaktifkan fusi."""
    xyxy, conf, cls = pred
    pm = (cls == PERSON) & (conf >= conf_p)
    body, sc = xyxy[pm].tolist(), conf[pm].tolist()
    if coco_pred is not None:
        cm = (coco_pred[2] == PERSON) & (coco_pred[1] >= conf_coco)
        body, sc = merge_person_boxes(body, sc, coco_pred[0][cm].tolist(), coco_pred[1][cm].tolist())
    heads, h_sc = [], []
    if conf_h is not None:
        hm = (cls == HEAD) & (conf >= conf_h)
        heads, h_sc = xyxy[hm].tolist(), conf[hm].tolist()
    det = deteksi_dan_hitung_orang(body, heads)
    for pi, hi in det['matched_pairs']:
        sc[pi] = max(sc[pi], h_sc[hi])
    det['scores'] = list(sc) + [h_sc[i] for i in det['unmatched_head_indices']]
    return det


def predict(model, source, imgsz, min_conf=0.10):
    """Yield (path, (H, W), (xyxy, conf, cls kanonik)); nama kelas dibaca dari model."""
    canon = {i: {'person': PERSON, 'head': HEAD}[n.lower()]
             for i, n in model.names.items() if n.lower() in ('person', 'head')}
    half = {'quantize': 16} if torch.cuda.is_available() else {}
    for r in model.predict(source=source, imgsz=imgsz, conf=min_conf, iou=0.65, classes=list(canon),
                           agnostic_nms=False, stream=True, verbose=False, **half):
        cls = np.array([canon[int(c)] for c in r.boxes.cls.tolist()], dtype=int)
        yield r.path, r.orig_shape, (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), cls)


def draw(frame, det, title=''):
    """Hijau = tubuh, oranye = orang yang hanya terlihat kepalanya."""
    vis = frame.copy()
    for boxes, color, thick in ((det['body_boxes'], (40, 200, 80), 2), (det['occluded_heads'], (0, 140, 255), 3)):
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
    text = f"{title} total={det['total']} (head-only={len(det['occluded_heads'])})"
    cv2.putText(vis, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(vis, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


class CCTVCounter:
    """Pakai di proyek: counter = CCTVCounter('models_final', 'D'); hasil = counter(frame_bgr)."""

    def __init__(self, folder, system=None):
        folder = Path(folder)
        cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        self.system = system or cfg['rekomendasi']
        s = cfg['systems'][self.system]
        self.imgsz = cfg['imgsz']
        self.conf = {k: s[k] for k in ('conf_p', 'conf_h', 'conf_coco')}
        self.model = YOLO(str(folder / s['weights']))
        self.coco = YOLO(str(folder / cfg['coco_weights'])) if s['conf_coco'] is not None else None

    def __call__(self, frame):
        pred = next(predict(self.model, frame, self.imgsz))[2]
        coco = next(predict(self.coco, frame, self.imgsz))[2] if self.coco else None
        return count_people(pred, coco_pred=coco, **self.conf)


def benchmark(folder, video, system=None, n=200, warmup=5):
    counter = CCTVCounter(folder, system)
    cap, times = cv2.VideoCapture(str(video)), []
    while len(times) < n + warmup:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        counter(frame)
        times.append(time.perf_counter() - t0)
    cap.release()
    if len(times) <= warmup:
        raise SystemExit('Video tidak terbaca atau terlalu pendek.')
    ms = 1000 * float(np.mean(times[warmup:]))
    print(f'Sistem {counter.system}: {ms:.1f} ms/frame = {1000 / ms:.1f} FPS ({len(times) - warmup} frame)')
    if torch.cuda.is_available():
        print(f'Puncak VRAM PyTorch: {torch.cuda.max_memory_reserved() / 1e9:.2f} GB (di luar konteks CUDA)')


if __name__ == '__main__':
    benchmark(*sys.argv[1:4])
