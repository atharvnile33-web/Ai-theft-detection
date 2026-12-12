"""Pose-angle features and the 35 review cues (from the pose and joint-angle catalog).

Per frame we compute a compact feature vector (joint angles, normalised distances and
visibility flags). Over a 30-frame window the 35 cues are evaluated. No single cue proves
theft: concealment-like cues raise the review score, ordinary look-alike cues (reaching,
crouching, carrying a basket...) and poor-visibility cues lower it.
"""
import warnings
import numpy as np

KEY_CONF, W, NF, NF_LSTM = 0.5, 30, 24, 18      # the optional LSTM model only uses the first 18 values
(ELB_L, ELB_R, KNEE_L, KNEE_R, LEAN, ARM_L, ARM_R, WH_L, WH_R, XH_L, XH_R,
 IW, TWIST, MISS_L, MISS_R, WS_L, WS_R, HEAD, ES_L, ES_R, EH_L, EH_R, PX, PY) = range(NF)


def _ang(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return np.nan if n < 1e-6 else float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def frame_features(xy, cf):
    """17 COCO keypoints (x, y) + confidences -> feature vector, or None if the torso is not visible."""
    ok = cf > KEY_CONF
    if not (ok[11] or ok[12]) or not (ok[5] or ok[6]):
        return None
    hip = xy[[11, 12]][ok[[11, 12]]].mean(0)
    sh = xy[[5, 6]][ok[[5, 6]]].mean(0)
    t = np.linalg.norm(hip - sh)
    if t < 15:
        return None
    tri = lambda a, b, c: _ang(xy[a], xy[b], xy[c]) if ok[a] and ok[b] and ok[c] else np.nan
    dist = lambda a, b: np.linalg.norm(xy[a] - xy[b]) / t if ok[a] and ok[b] else np.nan
    f = np.full(NF, np.nan)
    f[ELB_L], f[ELB_R] = tri(5, 7, 9), tri(6, 8, 10)
    f[KNEE_L], f[KNEE_R] = tri(11, 13, 15), tri(12, 14, 16)
    v = hip - sh
    f[LEAN] = np.degrees(np.arctan2(abs(v[0]), v[1]))
    f[ARM_L], f[ARM_R] = tri(7, 5, 11), tri(8, 6, 12)
    f[WH_L], f[WH_R], f[XH_L], f[XH_R] = dist(9, 11), dist(10, 12), dist(9, 12), dist(10, 11)
    f[IW] = dist(9, 10)
    if ok[5] and ok[6] and ok[11] and ok[12]:
        s, h = xy[6] - xy[5], xy[12] - xy[11]
        d = np.degrees(np.arctan2(s[1], s[0]) - np.arctan2(h[1], h[0]))
        f[TWIST] = (d + 180) % 360 - 180
    f[MISS_L], f[MISS_R] = 0.0 if ok[9] else 1.0, 0.0 if ok[10] else 1.0
    f[WS_L], f[WS_R] = dist(9, 5), dist(10, 6)
    f[HEAD] = 0.0 if (ok[0] or ok[1] or ok[2]) else 1.0
    f[ES_L], f[ES_R] = dist(5, 7), dist(6, 8)          # elbow to shoulder / elbow to hip: still measurable when the hand is hidden
    f[EH_L], f[EH_R] = dist(11, 7), dist(12, 8)
    f[PX], f[PY] = hip[0] / t, hip[1] / t              # body position in torso lengths, for walking speed
    return f


def _v(a):
    a = np.asarray(a, float)
    return a[~np.isnan(a)]


def mean(a, d=0.0):
    a = _v(a)
    return float(a.mean()) if a.size else d


def lo(a, d=999.0):
    a = _v(a)
    return float(a.min()) if a.size else d


def hi(a, d=0.0):
    a = _v(a)
    return float(a.max()) if a.size else d


def rng(a):
    a = _v(a)
    return float(a.max() - a.min()) if a.size > 1 else 0.0


def vel(a):
    return mean(np.abs(np.diff(np.asarray(a, float))))


def R(x, a, b):
    return float(np.clip((x - a) / (b - a), 0, 1))


def _smooth(X):
    """3-frame average (ignoring gaps) so keypoint jitter is not mistaken for hand movement."""
    out = X.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(1, len(X) - 1):
            out[t] = np.nanmean(X[t - 1:t + 2], axis=0)
    return out


def analyze(X):
    """X: list/array of feature vectors (at least W, newest last). Returns (review score 0-1, concealment-like cues, context cues)."""
    if len(X) < W:
        return 0.0, [], []
    XA = _smooth(np.asarray(X, float))     # up to ~3 s of history; most cues look only at the last W frames
    X = XA[-W:]
    with np.errstate(all="ignore"):
        eL, eR, kL, kR, lean, aL, aR, hL, hR, xL, xR, iw, tw, mL, mR, sL, sR, hd, esL, esR, ehL, ehR, px, py = [X[:, i] for i in range(NF)]
        hn, hx, xn, sn = np.fmin(hL, hR), np.fmax(hL, hR), np.fmin(xL, xR), np.fmin(sL, sR)
        emin, km, am, half = np.fmin(eL, eR), np.fmin(kL, kR), np.fmax(aL, aR), W // 2
        # "near" = hand at the waist/pocket with the elbow bent. An arm simply hanging straight down is NOT counted,
        # otherwise every person who picks up an item and lowers the arm would look like a concealment.
        far = hx > .8
        near = ((hL < .3) & (eL < 135)) | ((hR < .3) & (eR < 135))
        st, tr = 0, 0
        for i in range(W):                      # reach (hand far from hip) followed by hand at the hip/pocket
            if far[i]:
                st = 1
            elif near[i]:
                tr += st == 1
                st = 2
        T = tr >= 1
        n_near, nearf = int(near.sum()), float(near.mean())
        both = float(((hL < .35) & (hR < .35)).mean())
        miss, missmin = max(mean(mL), mean(mR)), min(mean(mL), mean(mR))
        ok2 = ~np.isnan(hL) & ~np.isnan(hR)
        corr = np.corrcoef(hL[ok2], hR[ok2])[0, 1] if ok2.sum() > 5 and hL[ok2].std() > 0 and hR[ok2].std() > 0 else 0.0
        # Hand disappears after a reach: the wrist was seen far out, then is lost for several frames while the elbow is still
        # seen close to the body (arm pulled back, hand inside a jacket, bag or pocket). A hand lost while the elbow is still
        # stretched out toward the shelf is only the shelf blocking the view, so it does not count.
        hid_n = 0
        for wd, ms, es, eh in ((WH_L, MISS_L, ES_L, EH_L), (WH_R, MISS_R, ES_R, EH_R)):
            reach_i = np.where(XA[:, wd] > .8)[0]
            if reach_i.size:
                after = slice(int(reach_i[0]) + 1, None)
                hid = (XA[after, ms] > .5) & ~np.isnan(XA[after, es]) & (XA[after, eh] < .95)
                if hid[-10:].any():                  # still hidden now, not something that happened long ago
                    hid_n = max(hid_n, int(hid.sum()))
        Hd = hid_n >= 4
        Tany = T or Hd
        walk = np.hypot(np.diff(px), np.diff(py))
        w1, w2 = mean(walk[:half]), mean(walk[half:])
        kl = _v(km)
        act = R((vel(hL) + vel(hR)) / 2, .01, .05)
        if Hd:                                   # the hand is hidden now, so judge the movement over the whole reach
            act = max(act, R((vel(XA[:, WH_L]) + vel(XA[:, WH_R])) / 2, .01, .05))
        cues = [  # (no., name, group, weight, match 0-1)   C = concealment-like, O = ordinary look-alike, Q = poor visibility
            (1, "Repeated shelf-to-body reach", "C", .7, R(tr, 0, 2)),
            (2, "Hand hidden behind torso", "Q", 0, R(miss, .3, .7) * (missmin < .3)),
            (3, "Low reach near lower shelf", "O", 0, R(hi(lean), 15, 40)),
            (4, "High shelf reach", "O", 0, R(hi(am), 90, 140)),
            (5, "Elbow flexion near chest", "C", .25, R(150 - lo(emin), 0, 40) * R(.9 - lo(sn), 0, .4)),
            (6, "Wrist crosses torso midline", "C", .25, R(.7 - lo(xn), 0, .3)),
            (7, "Both hands close to waist", "C", .3, R(both, .2, .6)),
            (8, "Hand approaches pocket area", "C", .8, T * R(n_near, 2, 8)),
            (9, "Hand approaches bag opening", "C", .15, T * R(.7 - lo(sn), 0, .3)),
            (10, "Concealment-like motion", "C", .7, Tany * (.5 + .5 * R(max(miss, nearf), .1, .4))),
            (11, "Brief torso twist toward bag", "C", .15, R(rng(tw), 15, 45) * (lo(hn) < .6)),
            (12, "Side-on body shielding", "C", .15, R(mean(np.abs(tw)), 30, 60) * R(150 - lo(emin), 0, 30)),
            (13, "Crouch beside display", "O", 0, R(150 - lo(km), 0, 30)),
            (14, "Deep squat and reach", "O", 0, R(110 - lo(km), 0, 30)),
            (15, "Kneel-like posture", "O", 0, R(mean(np.abs(kL - kR)), 25, 60)),
            (16, "Forward trunk bend", "O", 0, R(mean(lean), 15, 40)),
            (17, "Back turned with arm movement", "Q", 0, R(mean(hd), .5, .9)),
            (18, "One arm close, one arm reaching", "O", 0, R(mean(np.abs(hL - hR)), .3, .8)),
            (19, "Alternating hand-to-torso motion", "C", .25, R(rng(hL), .3, .8) * R(rng(hR), .3, .8) * (corr < -.2)),
            (20, "Rapid reach and retract", "C", .3, R(max(vel(eL), vel(eR)), 5, 15)),
            (21, "Repeated reach to same shelf zone", "O", 0, R(tr, 1, 3) * R(25 - (_v(am).std() if _v(am).size else 99), 0, 20)),
            (22, "Reach while scanning surroundings", "C", .15, (hi(hx) > .8) * R(rng(tw), 10, 35)),
            (23, "Hand-to-hand transfer-like motion", "C", .3, (lo(iw) < .35) * R(rng(iw), .4, .9)),
            (24, "Arms briefly occluded by display", "Q", 0, R(missmin, .3, .7)),
            (25, "Object carried close to torso", "O", 0, R(float(((eL < 130) & (eR < 130) & (sL < .7) & (sR < .7)).mean()), .5, .9)),
            (26, "Bag adjustment near shelf", "O", 0, R(.5 - lo(sn), 0, .25) * R(hi(hx), .6, 1)),
            (27, "Jacket or clothing adjustment", "O", 0, (tr == 0) * R(nearf, .1, .4)),
            (28, "Hand near opposite hip", "C", .35, R(.5 - lo(xn), 0, .25)),
            (29, "Leaning while body blocks view", "Q", 0, R(hi(lean), 20, 40) * R(miss, .3, .7)),
            (30, "Reach followed by quick turn-away", "C", .3, T * R(rng(tw[half:]), 15, 40)),
            (31, "Pause after reach", "C", .3, T * R(float(near[half:].mean()), .4, .9)),
            (32, "Two-arm manipulation near waist", "C", .25, R(float(((eL < 150) & (eR < 150) & (iw < .5)).mean()), .3, .7)),
            (33, "Reach while holding basket", "O", 0, R(abs(mean(eL) - mean(eR)), 25, 60)),
            (34, "Partial squat then stand", "O", 0, R(rng(km), 30, 60) * ((kl[-1] > 150) if kl.size else 0)),
            (35, "Multi-step reach-withdraw-walk", "C", .2, T * R(rng(kL) + rng(kR), 10, 40)),
            (36, "Hand disappears after reaching", "C", .75, R(hid_n, 2, 8)),
            (37, "Walks off right after reach", "C", .15, Tany * R(w2 - w1, .008, .03) * (w1 < .02)),
        ]
    mv = R(act, 0, .6)   # static poses near the waist only count when the hands are actually moving
    cues = [(n, nm, g, w, m * (mv if n in (5, 6, 7, 28, 32) else 1)) for n, nm, g, w, m in cues]
    keep = 1.0
    for _, _, g, w, m in cues:
        if g == "C":
            keep *= 1 - w * m
    damp = (1 - .3 * max([m for _, _, g, _, m in cues if g == "O"])) * (1 - .4 * (0 if Hd else max([m for _, _, g, _, m in cues if g == "Q"])))   # a hand lost after a reach is evidence, not poor visibility
    score = float(np.clip((1 - keep) * damp * (.6 + .4 * act), 0, 1))
    strong = [x for x in cues if x[2] == "C" and x[4] >= .4]
    if not (Tany and len(strong) >= 2) or act < .2:     # no reach-then-hand-to-body (or hand-disappears) sequence, or hardly any movement
        score = min(score, .4)                       # below the lowest alert limit: such a person can never be High
    c = sorted([x for x in cues if x[2] == "C" and x[4] >= .4], key=lambda x: -x[3] * x[4])[:4]
    o = sorted([x for x in cues if x[2] != "C" and x[4] >= .4], key=lambda x: -x[4])[:3]
    fmt = lambda x: "%02d %s" % (x[0], x[1])
    return score, [fmt(x) for x in c], [fmt(x) for x in o]
