"""Penghitung orang CCTV. Kelas kanonik: 0 = person, 1 = head."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _ensure_writable_yolo_config():
    if os.environ.get('YOLO_CONFIG_DIR'):
        return
    base = Path(os.environ.get('APPDATA', Path.home() / '.config')) if sys.platform.startswith('win') else Path.home() / '.config'
    cfg_dir = base / 'Ultralytics'
    probe_dir = cfg_dir if cfg_dir.exists() else base
    try:
        with tempfile.TemporaryFile(dir=probe_dir):
            return
    except OSError:
        tmp_cfg = Path(tempfile.gettempdir()) / 'ultralytics_cfg'
        tmp_cfg.mkdir(parents=True, exist_ok=True)
        os.environ['YOLO_CONFIG_DIR'] = str(tmp_cfg)


_ensure_writable_yolo_config()
if not torch.cuda.is_available():
    try:
        torch.set_num_threads(min(12, max(4, (os.cpu_count() or 4) * 3 // 4)))
    except RuntimeError:
        pass

from ultralytics import YOLO  # noqa: E402

PERSON, HEAD = 0, 1
DEFAULT_BODY_FLOOR = 0.25


def merge_person_boxes(boxes_a, scores_a, boxes_b, scores_b, iou_thr=0.65, iom_thr=0.80):
    """Gabungkan kotak person dua model tanpa hitung ganda (IoU, atau IoM dengan puncak kepala sejajar)."""
    boxes = np.array(list(boxes_a) + list(boxes_b), dtype=float).reshape(-1, 4)
    scores = np.array(list(scores_a) + list(scores_b), dtype=float)
    keep = []
    for i in np.argsort(-scores, kind='stable'):
        x1, y1, x2, y2 = boxes[i]
        if not keep:
            keep.append(i)
            continue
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


def _filter_non_duplicates(existing_boxes, cand_boxes, cand_scores, iou_thr=0.65, iom_thr=0.80):
    if not existing_boxes or not cand_boxes:
        return list(cand_boxes), list(cand_scores)
    k = np.asarray(existing_boxes, dtype=float).reshape(-1, 4)
    k_area = np.maximum((k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1]), 1e-6)
    extra_b, extra_s = [], []
    for cb, cs in zip(cand_boxes, cand_scores):
        x1, y1, x2, y2 = cb
        area = max((x2 - x1) * (y2 - y1), 1e-6)
        inter = (np.clip(np.minimum(x2, k[:, 2]) - np.maximum(x1, k[:, 0]), 0, None)
                 * np.clip(np.minimum(y2, k[:, 3]) - np.maximum(y1, k[:, 1]), 0, None))
        same_top = np.abs(y1 - k[:, 1]) <= 0.12 * np.maximum(y2 - y1, k[:, 3] - k[:, 1])
        dup = (inter / (area + k_area - inter) >= iou_thr) | ((inter / np.minimum(area, k_area) >= iom_thr) & same_top)
        if not dup.any():
            extra_b.append(cb)
            extra_s.append(cs)
    return extra_b, extra_s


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


def count_people(pred, conf_p, conf_h=None, conf_coco=None, coco_pred=None, body_floor=DEFAULT_BODY_FLOOR):
    """pred = (xyxy, conf, cls kanonik). conf_h=None berarti person saja; coco_pred mengaktifkan fusi.

    body_floor mempromosikan kotak tubuh berkepercayaan menengah yang cocok 1-ke-1 dengan
    kepala tanpa pasangan agar tubuh terlihat tidak salah dilabeli sebagai head-only (total tetap).
    """
    xyxy, conf, cls = pred
    pm = (cls == PERSON) & (conf >= conf_p)
    body, sc = [tuple(b) for b in xyxy[pm].tolist()], conf[pm].tolist()
    if coco_pred is not None:
        cm = (coco_pred[2] == PERSON) & (coco_pred[1] >= conf_coco)
        body, sc = merge_person_boxes(body, sc, coco_pred[0][cm].tolist(), coco_pred[1][cm].tolist())
    heads, h_sc = [], []
    if conf_h is not None:
        hm = (cls == HEAD) & (conf >= conf_h)
        heads, h_sc = [tuple(b) for b in xyxy[hm].tolist()], conf[hm].tolist()
    det = deteksi_dan_hitung_orang(body, heads)

    if conf_h is not None and body_floor is not None and det['unmatched_head_indices']:
        cand_b, cand_s = [], []
        if body_floor < conf_p:
            low_pm = (cls == PERSON) & (conf >= body_floor) & (conf < conf_p)
            cand_b = [tuple(b) for b in xyxy[low_pm].tolist()]
            cand_s = conf[low_pm].tolist()
        if coco_pred is not None:
            coco_floor = max(body_floor, 0.30)
            if coco_floor < conf_coco:
                low_cm = (coco_pred[2] == PERSON) & (coco_pred[1] >= coco_floor) & (coco_pred[1] < conf_coco)
                cand_b, cand_s = merge_person_boxes(
                    cand_b, cand_s, coco_pred[0][low_cm].tolist(), coco_pred[1][low_cm].tolist()
                )
        elif len(cand_b) > 1:
            cand_b, cand_s = merge_person_boxes(cand_b, cand_s, [], [])

        extra_b, extra_s = _filter_non_duplicates(body, cand_b, cand_s)
        if extra_b:
            unm_idx = det['unmatched_head_indices']
            sub = deteksi_dan_hitung_orang(extra_b, [heads[i] for i in unm_idx])
            if sub['matched_pairs']:
                matched_pairs = list(det['matched_pairs'])
                promoted_local = set()
                for epi, uhi in sub['matched_pairs']:
                    new_pi = len(body)
                    body.append(extra_b[epi])
                    sc.append(extra_s[epi])
                    matched_pairs.append((new_pi, unm_idx[uhi]))
                    promoted_local.add(uhi)
                still_unm = [unm_idx[j] for j in range(len(unm_idx)) if j not in promoted_local]
                det = {
                    'total': len(body) + len(still_unm),
                    'body_boxes': body,
                    'occluded_heads': [heads[i] for i in still_unm],
                    'unmatched_head_indices': still_unm,
                    'matched_pairs': matched_pairs,
                }

    for pi, hi in det['matched_pairs']:
        sc[pi] = max(sc[pi], h_sc[hi])
    det['scores'] = list(sc) + [h_sc[i] for i in det['unmatched_head_indices']]
    return det


def _class_map(model):
    canon = {int(i): {'person': PERSON, 'head': HEAD}[n.lower()]
             for i, n in model.names.items() if n.lower() in ('person', 'head')}
    lut_size = max(canon) + 1 if canon else 1
    lut = np.full(lut_size, -1, dtype=int)
    for raw_id, cid in canon.items():
        lut[raw_id] = cid
    return list(canon), lut


def _predict_frame(model, classes, lut, frame, imgsz, min_conf, half):
    r = model.predict(source=frame, imgsz=imgsz, conf=min_conf, iou=0.65, classes=classes,
                      agnostic_nms=False, stream=False, verbose=False, **half)[0]
    raw_cls = r.boxes.cls.cpu().numpy().astype(int)
    cls = lut[raw_cls] if len(raw_cls) else np.empty(0, dtype=int)
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), cls


def predict(model, source, imgsz, min_conf=0.10, batch=1):
    """Yield (path, (H, W), (xyxy, conf, cls kanonik)); nama kelas dibaca dari model."""
    classes, lut = _class_map(model)
    half = {'quantize': 16} if torch.cuda.is_available() else {}
    for r in model.predict(source=source, imgsz=imgsz, conf=min_conf, iou=0.65, classes=classes,
                           agnostic_nms=False, batch=batch, stream=True, verbose=False, **half):
        raw_cls = r.boxes.cls.cpu().numpy().astype(int)
        cls = lut[raw_cls] if len(raw_cls) else np.empty(0, dtype=int)
        yield r.path, r.orig_shape, (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), cls)


def draw(frame, det, title='', show_text=True):
    """Hijau = tubuh, oranye = orang yang hanya terlihat kepalanya."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    body_thick = max(2, int(round(w / 640.0 * 1.6)))
    head_thick = body_thick + 1
    for boxes, color, thick in ((det['body_boxes'], (40, 200, 80), body_thick),
                                (det['occluded_heads'], (0, 140, 255), head_thick)):
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)

    if not show_text:
        return vis

    prefix = f'{title} ' if title else ''
    text = f"{prefix}total={det['total']} (head-only={len(det['occluded_heads'])})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.50, min(1.0, (w / 960.0) * 0.78))
    font_thick = 2 if font_scale >= 0.65 else 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thick)
    max_tw = max(40, w - 24)
    if tw > max_tw:
        font_scale = max(0.38, font_scale * (max_tw / float(tw)))
        font_thick = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thick)

    pad_x, pad_y = 8, 6
    cv2.rectangle(vis, (8, 8), (min(w - 8, 8 + tw + pad_x * 2), min(h - 8, 8 + th + baseline + pad_y * 2)), (15, 23, 42), -1)
    cv2.putText(vis, text, (8 + pad_x, 8 + pad_y + th), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)
    return vis


class CCTVCounter:
    """Pakai di proyek: counter = CCTVCounter('models_final', 'D'); hasil = counter(frame_bgr)."""

    def __init__(self, folder, system=None, body_floor=DEFAULT_BODY_FLOOR):
        folder = Path(folder)
        cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        self.system = system or cfg['rekomendasi']
        s = cfg['systems'][self.system]
        self.imgsz = cfg['imgsz']
        self.body_floor = body_floor
        self.conf = {k: s[k] for k in ('conf_p', 'conf_h', 'conf_coco')}
        self._half = {'quantize': 16} if torch.cuda.is_available() else {}

        self.model = YOLO(str(folder / s['weights']))
        self._main_classes, self._main_lut = _class_map(self.model)
        if s['conf_h'] is not None:
            cands = [s['conf_p'], s['conf_h']]
            if body_floor is not None:
                cands.append(body_floor)
            self.min_conf_main = float(min(cands))
        else:
            self.min_conf_main = float(s['conf_p'])

        self.coco = YOLO(str(folder / cfg['coco_weights'])) if s['conf_coco'] is not None else None
        if self.coco is not None:
            self._coco_classes, self._coco_lut = _class_map(self.coco)
            if s['conf_h'] is not None and body_floor is not None:
                self.min_conf_coco = float(min(s['conf_coco'], max(body_floor, 0.30)))
            else:
                self.min_conf_coco = float(s['conf_coco'])
        else:
            self._coco_classes, self._coco_lut, self.min_conf_coco = None, None, None

    def __call__(self, frame):
        with torch.inference_mode():
            pred = _predict_frame(self.model, self._main_classes, self._main_lut, frame,
                                  self.imgsz, self.min_conf_main, self._half)
            coco = (_predict_frame(self.coco, self._coco_classes, self._coco_lut, frame,
                                   self.imgsz, self.min_conf_coco, self._half)
                    if self.coco is not None else None)
        return count_people(pred, coco_pred=coco, body_floor=self.body_floor, **self.conf)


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
