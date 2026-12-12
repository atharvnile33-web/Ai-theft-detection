"""Face privacy helpers.

Only the person flagged as a threat keeps a visible face. Everybody else is pixelated and blurred
in the live view and in the photo that is saved and e-mailed. No face recognition is done: faces
are located from the pose keypoints (nose, eyes, ears), with a Haar detector as a back-up for
people the pose model missed.
"""
import cv2
import numpy as np

_cascade = None


def head_box(kp, cf, box, shape, conf=0.3):
    """Rectangle (x1, y1, x2, y2) that covers one person's head, with a safe margin."""
    H, W = shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in box]
    bh = max(by2 - by1, 1.0)
    vis = [i for i in range(5) if cf[i] > conf]
    s = 0.0
    if cf[3] > conf and cf[4] > conf:                       # ear to ear
        s = max(s, float(np.linalg.norm(kp[3] - kp[4])) * 1.7)
    if cf[1] > conf and cf[2] > conf:                       # eye to eye
        s = max(s, float(np.linalg.norm(kp[1] - kp[2])) * 3.2)
    if cf[5] > conf and cf[6] > conf:                       # shoulder width
        s = max(s, float(np.linalg.norm(kp[5] - kp[6])) * 0.62)
    s = max(s, 0.13 * bh)
    if vis:
        cx, cy = kp[vis].mean(0)
        cy -= 0.08 * s
    else:                                                   # no head points: top of the body box
        cx, cy = (bx1 + bx2) / 2.0, by1 + 0.08 * bh
        s = max(s, 0.2 * bh)
    hw, hh = 0.85 * s, 1.0 * s
    x1, y1, x2, y2 = cx - hw, cy - hh, cx + hw, cy + hh
    return (max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2)))


def obscure(img, x1, y1, x2, y2):
    """Pixelate and blur a rectangle so it cannot be recovered."""
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (max(2, w // 8), max(2, h // 8)), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    k = max(3, (w // 3) | 1)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (k, k), 0)


def haar_faces(img):
    """Frontal faces found by a Haar detector (back-up for people the pose model did not see)."""
    global _cascade
    try:
        if _cascade is None:
            _cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if _cascade.empty():
            return []
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sc = 1.0
        if g.shape[1] > 480:
            sc = 480.0 / g.shape[1]
            g = cv2.resize(g, None, fx=sc, fy=sc)
        found = _cascade.detectMultiScale(g, 1.15, 5, minSize=(22, 22))
        return [(x / sc, y / sc, w / sc, h / sc) for (x, y, w, h) in found]
    except Exception:
        return []


def anonymise(img, raw, heads, keep_ids, extra_faces=()):
    """Blur every head in `heads` ({id: box}) except the ids in keep_ids, plus extra faces.

    img is modified in place. The kept heads are copied back from `raw` last, so a flagged
    person's face stays clear even if someone stands in front of it.
    """
    keep = [heads[i] for i in keep_ids if i in heads]
    for pid, hb in heads.items():
        if pid not in keep_ids:
            obscure(img, *hb)
    for (x, y, w, h) in extra_faces:
        cx, cy = x + w / 2.0, y + h / 2.0
        if any(k[0] - 0.3 * (k[2] - k[0]) <= cx <= k[2] + 0.3 * (k[2] - k[0]) and
               k[1] - 0.3 * (k[3] - k[1]) <= cy <= k[3] + 0.3 * (k[3] - k[1]) for k in keep):
            continue                                          # this is the flagged person's own face
        obscure(img, x - 0.2 * w, y - 0.25 * h, x + 1.2 * w, y + 1.25 * h)
    for (x1, y1, x2, y2) in keep:
        img[y1:y2, x1:x2] = raw[y1:y2, x1:x2]
