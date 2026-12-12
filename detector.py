"""Per-frame detection: people + body points, movement scoring, optional item check.

Used by the live cameras (engine.py) and by the test script (evaluate.py), so both give the same result.
"""
import os
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

from cues import frame_features, analyze, W, NF_LSTM, KEY_CONF
from privacy import head_box
from store import BASE

CONFIRM = 5            # consecutive checks above the limit before a person is called High
ITEM_EVERY = 3         # the item model runs on every 3rd frame
ITEM_MEMORY = 90       # an item seen in the hand within this many frames still counts (about 3 s)
ITEM_GONE = 12         # ...and it must have been out of sight for at least this many frames
# COCO classes that are small shop items a person can hold
ITEMS = {39: "bottle", 40: "glass", 41: "cup", 46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
         65: "remote", 67: "phone", 73: "book", 76: "scissors", 77: "soft toy", 79: "toothbrush", 32: "ball"}


def load_keras(name):
    p = os.path.join(BASE, "model", name)
    if not os.path.exists(p):
        return None
    from tensorflow.keras.models import load_model
    return load_model(p)


def pick_weights():
    own = os.path.join(BASE, "model", "best.pt")
    if os.path.exists(own):
        return own
    try:
        import torch
        if torch.cuda.is_available():
            return "yolov8s-pose.pt"
    except Exception:
        pass
    return "yolov8n-pose.pt"


class Track:
    """State kept for one tracked person."""
    def __init__(self):
        self.buf = deque(maxlen=3 * W)
        self.raw = self.shown = 0.0
        self.streak = 0
        self.cues = ([], [])
        self.seen = self.evaluated = 0
        self.alerted = 0.0
        self.crops, self.mot, self.prev = deque(maxlen=W), deque(maxlen=W), None
        self.item_n, self.item_name = -10 ** 9, ""
        self.history = []                      # raw scores, used by the test script


def level_of(tr, thr):
    if tr.streak >= CONFIRM:
        return "High"
    return "Medium" if tr.shown >= 0.6 * thr else "Low"


def score_window(buf, lstm=None):
    if len(buf) < W:
        return 0.0, [], []
    sc, cm, ctx = analyze(list(buf))
    if lstm is not None:
        try:
            x = np.array(list(buf)[-W:], dtype="float32")[:, :NF_LSTM]
            x[:, [0, 1, 2, 3, 4, 5, 6, 12]] /= 180.0
            sc = float(lstm.predict(np.nan_to_num(x).reshape(1, W, NF_LSTM), verbose=0)[0][-1])
        except Exception:
            pass
    return sc, cm, ctx


def cnn_score(model, crops, motion):
    if len(crops) < W or not len(motion) or float(np.mean(motion)) < 0.15:
        return 0.0
    x = (np.array(crops, dtype="float32") / 255.0).reshape(1, W, 64, 64, 3)
    try:
        return float(model.predict(x, verbose=0)[0][-1])
    except Exception:
        return 0.0


def image_prob(model, raw, box):
    try:
        h, w = model.input_shape[1:3]
        x1, y1, x2, y2 = [max(0, int(v)) for v in box]
        crop = raw[y1:y2, x1:x2]
        if crop.shape[0] < 16 or crop.shape[1] < 16:
            return None
        crop = cv2.cvtColor(cv2.resize(crop, (w, h)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0
        return float(np.ravel(model.predict(crop[None], verbose=0))[0])
    except Exception:
        return None


def item_in_hand(kp, cf, box, items):
    """Name of an item whose box touches one of this person's wrists, else ''."""
    h = max(float(box[3] - box[1]), 1.0)
    for w in (9, 10):
        if cf[w] <= KEY_CONF:
            continue
        x, y = kp[w]
        for (x1, y1, x2, y2, name) in items:
            m = 0.06 * h + 0.25 * max(x2 - x1, y2 - y1)
            if x1 - m <= x <= x2 + m and y1 - m <= y <= y2 + m:
                return name
    return ""


class Detector:
    def __init__(self, cfg, status=None):
        say = status or (lambda m: None)
        self.mode = cfg.get("model", "pose_lstm")
        say("Loading the pose model...")
        self.pose = YOLO(pick_weights())
        self.lstm = self.cnn = self.img = self.items = None
        self.img_state = self.item_state = "off"
        if self.mode == "cnn_lstm":
            self.cnn = load_keras("cnn_lstm.h5")
            if self.cnn is None:
                raise RuntimeError("model/cnn_lstm.h5 not found. Put your trained CNN-LSTM file in the model folder.")
        else:
            try:
                self.lstm = load_keras("lstm.h5")
            except Exception:
                self.lstm = None
        if cfg.get("image_check"):
            try:
                self.img = load_keras("model.h5")
                self.img_state = "on" if self.img is not None else "missing"
            except Exception:
                self.img_state = "failed"
        if cfg.get("item_check"):
            say("Loading the item model...")
            try:
                own = os.path.join(BASE, "model", "items.pt")
                self.items = YOLO(own if os.path.exists(own) else "yolov8n.pt")
                self.item_state = "on"
            except Exception:
                self.item_state = "failed"
        self.tracks, self.item_boxes, self.item_ran = {}, [], -10 ** 9
        self.keep_all, self.finished = False, []     # the test script keeps every score of every person

    def _run_items(self, raw, n):
        if self.items is None or n % ITEM_EVERY:
            return
        try:
            r = self.items.predict(raw, classes=list(ITEMS), conf=0.35, verbose=False)[0]
            b = r.boxes
            self.item_boxes = [(*map(float, xy), ITEMS.get(int(c), "item"))
                               for xy, c in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy())] if b is not None and len(b) else []
            self.item_ran = n
        except Exception:
            self.item_boxes = []

    def process(self, raw, n, thr):
        """Returns (people, heads). people: dicts with pid, kp, cf, box, tr, level."""
        Hh = raw.shape[0]
        r = self.pose.track(raw, persist=True, verbose=False, conf=0.5)[0]
        self._run_items(raw, n)
        people = []
        if r.keypoints is not None and len(r.keypoints):
            xy = r.keypoints.xy.cpu().numpy()
            if xy.ndim != 3 or xy.shape[1] != 17:
                raise RuntimeError("The pose model must have 17 body points (the standard YOLOv8 pose format).")
            cf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(xy.shape[:2])
            ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else list(range(len(xy)))
            for p, c, pid, b in zip(xy, cf, ids, r.boxes.xyxy.cpu().numpy()):
                tr = self.tracks.setdefault(int(pid), Track())
                tr.seen = n
                usable = float(b[3] - b[1]) >= 0.15 * Hh and int((c > KEY_CONF).sum()) >= 8
                if self.items is not None and self.item_ran == n:
                    name = item_in_hand(p, c, b, self.item_boxes)
                    if name:
                        tr.item_n, tr.item_name = n, name
                f = frame_features(p, c) if usable else None
                if f is not None:
                    tr.buf.append(f)
                    if self.mode == "cnn_lstm":
                        self._crop(tr, raw, b)
                    if n - tr.evaluated >= 2:
                        tr.evaluated = n
                        self._score(tr, raw, b, n, thr)
                elif not usable:
                    tr.raw, tr.streak, tr.shown = 0.0, 0, tr.shown * 0.8
                people.append(dict(pid=int(pid), kp=p, cf=c, box=b, tr=tr, level=level_of(tr, thr)))
        for k in [k for k, t in self.tracks.items() if n - t.seen > 90]:
            if self.keep_all:
                self.finished.append(self.tracks[k].history)
            del self.tracks[k]
        heads = {pi["pid"]: head_box(pi["kp"], pi["cf"], pi["box"], raw.shape) for pi in people}
        return people, heads

    def _crop(self, tr, raw, b):
        x1, y1, x2, y2 = [max(0, int(v)) for v in b]
        crop = raw[y1:y2, x1:x2]
        if crop.shape[0] >= 8 and crop.shape[1] >= 8:
            crop = cv2.resize(crop, (64, 64))
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if tr.prev is not None:
                fl = cv2.calcOpticalFlowFarneback(tr.prev, g, None, .5, 2, 9, 2, 5, 1.1, 0)
                tr.mot.append(float(np.mean(np.linalg.norm(fl, axis=2))))
            tr.prev = g
            tr.crops.append(crop)

    def _score(self, tr, raw, b, n, thr):
        sc, cm, ctx = score_window(tr.buf, self.lstm)
        if self.mode == "cnn_lstm":
            sc = cnn_score(self.cnn, tr.crops, tr.mot)
        # item check: an item was in the hand a moment ago and is now out of sight. Only strengthens a
        # pose result that is already suspicious; it can never raise an alert by itself.
        if self.items is not None and sc >= 0.3 and ITEM_GONE <= n - tr.item_n <= ITEM_MEMORY:
            sc = min(1.0, sc + 0.15)
            cm = list(cm) + ["%s was in the hand and is no longer visible" % tr.item_name.capitalize()]
        if self.img is not None and sc >= 0.4:
            ip = image_prob(self.img, raw, b)
            if ip is not None:
                sc = 0.7 * sc + 0.3 * ip
        tr.raw, tr.cues = sc, (cm, ctx)
        tr.shown = 0.5 * tr.shown + 0.5 * sc
        tr.streak = tr.streak + 1 if sc >= thr else 0
        tr.history.append(sc)
        if not self.keep_all and len(tr.history) > 5000:
            del tr.history[:1000]
