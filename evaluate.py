"""Measure how well the system works on your own video clips.

Put clips in two folders:
    test_clips/normal/   normal shopping (picking items, phone into pocket, browsing...)
    test_clips/theft/    acted concealment (item taken and hidden)
Then run:   python evaluate.py            (or double-click evaluate.bat)
            python evaluate.py --items    (also use the item check)
            python evaluate.py D:\\my_clips

A clip counts as "alert" if any person in it reaches High threat at least once. The script writes
results/evaluation_<date>.csv (one row per clip) and results/evaluation_<date>.txt (the summary with
accuracy, precision, recall, F1-score and the best alert limit).
"""
import os, sys, csv, time, glob, argparse, datetime as dt

import cv2

from store import BASE, load_settings
from detector import Detector, CONFIRM

VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv")
LABELS = {"normal": 0, "theft": 1, "shoplifting": 1, "suspicious": 1}
GRID = [round(0.5 + 0.05 * i, 2) for i in range(9)]          # 0.50 ... 0.90


def flagged(histories, thr):
    for h in histories:
        run = 0
        for v in h:
            run = run + 1 if v >= thr else 0
            if run >= CONFIRM:
                return True
    return False


def run_clip(path, cfg, thr, stride):
    det = Detector(cfg)
    det.keep_all = True
    cap = cv2.VideoCapture(path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = read = 0
    first_alert, t0 = None, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        read += 1
        if (read - 1) % stride:
            continue
        n += 1
        people, _ = det.process(frame, n, thr)
        if first_alert is None and any(p["level"] == "High" for p in people):
            first_alert = read / vfps
    cap.release()
    hist = det.finished + [t.history for t in det.tracks.values()]
    took = time.time() - t0
    return dict(hist=hist, frames=n, speed=n / took if took else 0, first_alert=first_alert,
                max_score=max((max(h) for h in hist if h), default=0.0), people=len(hist))


def metrics(pairs):
    tp = sum(1 for y, p in pairs if y and p)
    tn = sum(1 for y, p in pairs if not y and not p)
    fp = sum(1 for y, p in pairs if not y and p)
    fn = sum(1 for y, p in pairs if y and not p)
    acc = (tp + tn) / len(pairs) if pairs else 0
    pre = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, acc=acc, pre=pre, rec=rec, f1=f1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=os.path.join(BASE, "test_clips"))
    ap.add_argument("--items", action="store_true", help="also use the item check (downloads yolov8n.pt once)")
    ap.add_argument("--stride", type=int, default=1, help="use every Nth frame (2 = twice as fast, less accurate)")
    a = ap.parse_args()
    cfg = load_settings()
    cfg["item_check"] = a.items
    cfg["image_check"] = False
    thr = float(cfg["threshold"])
    clips = []
    for sub, y in LABELS.items():
        for p in sorted(glob.glob(os.path.join(a.folder, sub, "*"))):
            if p.lower().endswith(VIDEO):
                clips.append((p, y))
    if not clips:
        os.makedirs(os.path.join(a.folder, "normal"), exist_ok=True)
        os.makedirs(os.path.join(a.folder, "theft"), exist_ok=True)
        print("No clips found. Put videos in:\n  %s\n  %s\nand run this again."
              % (os.path.join(a.folder, "normal"), os.path.join(a.folder, "theft")))
        return 1
    print("Testing %d clips (alert limit %.2f, item check %s)\n" % (len(clips), thr, "on" if a.items else "off"))
    res = []
    for i, (p, y) in enumerate(clips, 1):
        r = run_clip(p, cfg, thr, max(1, a.stride))
        r.update(path=p, y=y, pred=flagged(r["hist"], thr))
        res.append(r)
        mark = "ok " if r["pred"] == bool(y) else "MISS" if y else "FALSE ALARM"
        print("[%d/%d] %-40s %-7s -> %-8s %s  (max score %.2f, %.1f frames/s)"
              % (i, len(clips), os.path.basename(p)[:40], "theft" if y else "normal",
                 "alert" if r["pred"] else "no alert", mark, r["max_score"], r["speed"]))
    m = metrics([(r["y"], r["pred"]) for r in res])
    sweep = [(t, metrics([(r["y"], flagged(r["hist"], t)) for r in res])) for t in GRID]
    best = max(sweep, key=lambda s: (round(s[1]["f1"], 3), round(s[1]["acc"], 3), -abs(s[0] - thr)))   # ties: stay near the current limit
    os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    cpath = os.path.join(BASE, "results", "evaluation_%s.csv" % stamp)
    with open(cpath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "true label", "result", "correct", "max score", "first alert (s)", "people tracked", "frames", "frames per second"])
        for r in res:
            w.writerow([os.path.basename(r["path"]), "theft" if r["y"] else "normal", "alert" if r["pred"] else "no alert",
                        "yes" if r["pred"] == bool(r["y"]) else "no", round(r["max_score"], 3),
                        round(r["first_alert"], 1) if r["first_alert"] is not None else "", r["people"], r["frames"], round(r["speed"], 1)])
    speeds = [r["speed"] for r in res if r["speed"]]
    lines = ["Evaluation on %s" % dt.datetime.now().strftime("%d-%m-%Y %H:%M"),
             "Clips: %d (theft %d, normal %d)   Alert limit: %.2f   Item check: %s"
             % (len(res), sum(r["y"] for r in res), sum(1 - r["y"] for r in res), thr, "on" if a.items else "off"), "",
             "                     Predicted alert   Predicted no alert",
             "Actual theft         %8d          %8d" % (m["tp"], m["fn"]),
             "Actual normal        %8d          %8d" % (m["fp"], m["tn"]), "",
             "Accuracy   %.1f%%" % (100 * m["acc"]), "Precision  %.2f" % m["pre"], "Recall     %.2f" % m["rec"],
             "F1-score   %.2f" % m["f1"],
             "Speed      %.1f frames per second (average)" % (sum(speeds) / len(speeds) if speeds else 0), "",
             "Alert limit   Accuracy  Precision  Recall  F1"]
    for t, s in sweep:
        lines.append("   %.2f       %5.1f%%    %.2f      %.2f   %.2f%s" % (t, 100 * s["acc"], s["pre"], s["rec"], s["f1"],
                                                                          "   <- best" if t == best[0] else ""))
    lines += ["", "Best alert limit on these clips: %.2f (set it in Control panel > Detection)." % best[0],
              "These numbers are only valid for these clips, this camera view and this lighting."]
    tpath = cpath[:-4] + ".txt"
    with open(tpath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print("\nSaved:\n  %s\n  %s" % (cpath, tpath))
    return 0


if __name__ == "__main__":
    sys.exit(main())
