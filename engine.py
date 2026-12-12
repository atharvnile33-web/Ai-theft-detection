"""Camera workers: read video, run the detector, draw, record clips and raise alerts."""
import os, time, threading, datetime as dt
from collections import deque

import cv2
import numpy as np

from detector import Detector
from privacy import haar_faces, anonymise
from overlay import corner_box, person_label, live_stamp, clip_stamp, alert_card
from store import CAP, CLIPS, TS_FMT, sql, load_settings, cam_label, audit, log
from notify import send_mail, explain, retryable

PAIRS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
         (13, 15), (12, 14), (14, 16)]
COLORS = {"Low": (112, 160, 84), "Medium": (70, 155, 205), "High": (74, 74, 190)}   # BGR, muted
ORDER = {"-": -1, "Low": 0, "Medium": 1, "High": 2}
RESEND_GAP = 60            # seconds before the same person can trigger another alert
CLIP_FPS = 12              # frames per second kept for the alert clip
KEY_CONF = 0.5


def draw_person(img, pi, skeleton=True):
    """Live view: skeleton, box and threat label. Saved photo (skeleton=False): box and label only."""
    p, c, b, tr, lv = pi["kp"], pi["cf"], pi["box"], pi["tr"], pi["level"]
    col = COLORS[lv]
    if skeleton:
        for a, d in PAIRS:
            if c[a] > KEY_CONF and c[d] > KEY_CONF:
                cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[d])), col, 2, cv2.LINE_AA)
        for k, (q, cq) in enumerate(zip(p, c)):
            if k >= 5 and cq > KEY_CONF:
                cv2.circle(img, (int(q[0]), int(q[1])), 3, (90, 200, 235), -1, cv2.LINE_AA)
    corner_box(img, b, col, strong=lv == "High")
    score = tr.raw if lv == "High" else tr.shown
    text = ("Flagged person  %d%%" % round(score * 100)) if not skeleton else ("%s threat  %d%%" % (lv, round(score * 100)))
    person_label(img, b, text, col)


class ClipWriter:
    """H.264 MP4 through the ffmpeg that comes with imageio-ffmpeg (plays in the browser and on phones). Falls back to OpenCV's MPEG-4 writer, which plays in VLC and the Windows player."""
    def __init__(self, path, fps, size):
        self.proc = self.cv = None
        try:
            import subprocess, imageio_ffmpeg
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", "%dx%d" % size, "-r", "%g" % fps, "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         creationflags=0x08000000 if os.name == "nt" else 0)
        except Exception:
            self.proc = None
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def ok(self):
        return self.proc is not None or (self.cv is not None and self.cv.isOpened())

    def write(self, img):
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        else:
            self.cv.write(img)

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=60)
            except Exception:
                self.proc.kill()
        elif self.cv is not None:
            self.cv.release()


def write_clip(frames, path, suspects, blur, label):
    """frames: list of (time, jpeg bytes, heads {pid: box}, boxes {pid: box}). Faces of everyone except the
    flagged people are blurred in every frame, like in the photo."""
    if len(frames) < 3:
        return False
    span = max(frames[-1][0] - frames[0][0], 0.1)
    fps = float(min(15, max(4, round((len(frames) - 1) / span))))
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    s = min(1.0, 960.0 / w)
    size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
    out = ClipWriter(path, fps, size)
    if not out.ok():
        return False
    try:
        for t, jpg, heads, boxes in frames:
            raw = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            img = raw.copy()
            if blur:
                anonymise(img, raw, heads, suspects, haar_faces(raw))
            seen = [pid for pid in suspects if pid in boxes]
            for pid in seen:
                corner_box(img, boxes[pid], COLORS["High"], strong=True)
                person_label(img, boxes[pid], "Flagged person", COLORS["High"])
            clip_stamp(img, label, dt.datetime.fromtimestamp(t), bool(seen))
            out.write(cv2.resize(img, size) if s < 1 else img[:size[1], :size[0]])
    finally:
        out.close()
    return os.path.exists(path) and os.path.getsize(path) > 0


# ---------- alert messages ----------
def event_row(eid):
    r = sql("SELECT id,ts,frame,conf,image,cues,cam,clip FROM events WHERE id=?", (eid,))
    return dict(zip(("id", "ts", "frame", "conf", "image", "cues", "cam", "clip"), r[0])) if r else None


def _h(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def nice_time(ts, short=False):
    """'23-10-2026 12:07:45' -> 'Fri, 23 Oct 2026 at 12:07:45 PM' (short: '23 Oct, 12:07 PM')."""
    try:
        d = dt.datetime.strptime(ts, TS_FMT)
    except (TypeError, ValueError):
        return ts or "-"
    if short:
        return d.strftime("%d %b, %I:%M %p").replace(" 0", " ")
    return d.strftime("%a, %d %b %Y at ") + d.strftime("%I:%M:%S %p").lstrip("0")


def alert_text(cfg, ev):
    store = cfg.get("store_name") or ""
    return ("Possible theft was detected%s.\n\nCamera / location: %s\nPhoto taken: %s\nFrame number: %s\n"
            "Threat level: High (%.2f)\nPose cues matched: %s\n\n"
            "Attached: a photo of the flagged person%s. Faces of everyone else are blurred.\n"
            "A movement pattern is not proof of theft - please check the footage before taking any action, "
            "and mark the alert as Theft or False alarm in the Control panel.\n\n- Retail Theft Detection System"
            % ((" at " + store) if store else "", ev["cam"] or "-", nice_time(ev["ts"]), ev["frame"], ev["conf"], ev["cues"] or "-",
               " and a short video clip" if ev.get("clip") else ""))


def alert_html(cfg, ev, photo):
    store = cfg.get("store_name") or ""
    parts = (ev["cues"] or "-").split(" | Ordinary-looking context: ", 1)
    cues, ctx = parts[0], (parts[1] if len(parts) > 1 else "")
    row = lambda k, v: ('<tr><td style="padding:6px 12px 6px 0;color:#53606c;white-space:nowrap;vertical-align:top">%s</td>'
                        '<td style="padding:6px 0;color:#222b33;font-weight:600">%s</td></tr>' % (k, v))
    img = ('<img src="cid:{cid}" alt="Alert photo" style="display:block;width:100%;max-width:560px;border:1px solid #cdd1d6;'
           'border-radius:3px;margin:14px 0">') if photo else ""
    return ('<div style="background:#f1f2f4;padding:20px 10px;font-family:Segoe UI,Roboto,Arial,sans-serif">'
            '<div style="max-width:600px;margin:0 auto;background:#fff;border:1px solid #d6d9de;border-radius:4px">'
            '<div style="background:#2f3e4e;color:#fff;padding:14px 20px;font-size:16px;font-weight:600">Retail Theft Detection'
            '<span style="color:#aab5c1;font-weight:400;font-size:13px">%s</span></div>'
            '<div style="padding:18px 20px"><div style="border-left:5px solid #b44848;padding:4px 12px;margin-bottom:12px">'
            '<div style="color:#9a3a3a;font-size:18px;font-weight:600">Possible theft detected</div>'
            '<div style="color:#53606c;font-size:13px">Please check the footage before taking any action.</div></div>'
            '<table style="border-collapse:collapse;font-size:14px">%s%s%s%s</table>%s'
            '<p style="font-size:13px;color:#53606c;margin:0 0 6px"><b>Movement cues:</b> %s</p>%s'
            '<p style="font-size:13px;color:#53606c;margin:12px 0 0">%s Faces of everyone except the flagged person are '
            'blurred. A movement pattern is not proof of theft. After checking, mark the alert as Theft or False alarm in '
            'the Control panel.</p></div>'
            '<div style="border-top:1px solid #e3e5e8;padding:10px 20px;font-size:12px;color:#8a949f">Made by Atharv Nile</div>'
            '</div></div>'
            % (("  &middot;  " + _h(store)) if store else "", row("Camera", _h(ev["cam"] or "-")), row("Photo taken", _h(nice_time(ev["ts"]))),
               row("Threat level", '<span style="color:#a2403d">High (%.2f)</span>' % ev["conf"]), row("Frame", ev["frame"]),
               img, _h(cues), ('<p style="font-size:13px;color:#8a949f;margin:0">Ordinary-looking context: %s</p>' % _h(ctx)) if ctx else "",
               "The video clip is attached." if ev.get("clip") else "The photo is attached."))


PERMANENT = ("rejected the login", "not set up", "refused an email address")


def send_event(eid):
    """Email for one saved alert (photo, and the clip when there is one). Network failures are retried later."""
    cfg, ev = load_settings(), event_row(eid)
    if not ev:
        return
    photo = os.path.join(CAP, ev["image"]) if ev["image"] else None
    clip = os.path.join(CLIPS, ev["clip"]) if ev.get("clip") else None
    try:
        send_mail(cfg, "Theft alert - %s - %s" % (ev["cam"] or "camera", nice_time(ev["ts"], short=True)), alert_text(cfg, ev), [photo, clip],
                  html=alert_html(cfg, ev, photo), inline=photo)
        res = "Sent"
    except Exception as e:
        msg = explain(e).rstrip(".")
        res = "Failed: " + msg + (". Will try again automatically." if retryable(e) else ".")
        sql("UPDATE events SET mail_tries=COALESCE(mail_tries,0)+1 WHERE id=?", (eid,))
    sql("UPDATE events SET mail=? WHERE id=?", (res, eid))


def send_notice(subject, text):
    """Short service message (camera offline, daily summary...) by email."""
    cfg = load_settings()
    if cfg.get("app_password"):
        try:
            send_mail(cfg, subject, text)
        except Exception as e:
            log.warning("notice mail failed: %s", explain(e))


class CameraEngine:
    def __init__(self, cam):
        self.cam = dict(cam)
        self.id = int(cam["id"])
        self.running, self.jpg, self.thread, self.t0 = False, None, None, 0.0
        self.offline_since, self.offline_noted = None, False
        self.stat = {"people": 0, "fps": 0, "frame": 0, "msg": "Stopped", "threat": "-", "res": "-",
                     "src": "-", "cam_fps": "-", "score": 0.0, "img_check": "off", "item_check": "off"}
        self.last_alert, self._haar, self._last_buf = 0.0, [], 0.0
        self.pre, self.pending = deque(), []
        self.lock = threading.Lock()

    @property
    def label(self):
        return cam_label(self.cam)

    def start(self):
        if self.thread and self.thread.is_alive():
            self.running = False
            self.thread.join(timeout=5)
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True, name="cam%d" % self.id)
        self.thread.start()

    def stop(self):
        self.running = False

    def _open(self, src):
        if isinstance(src, int) and os.name == "nt":
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(src)
        if isinstance(src, int) and self.cam.get("res", "auto") != "auto":
            try:
                w_, h_ = [int(v) for v in self.cam["res"].split("x")]
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w_)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h_)
            except ValueError:
                pass
        if not cap.isOpened():
            cap.release()
            return None
        cf_ = cap.get(cv2.CAP_PROP_FPS)
        self.stat["cam_fps"] = round(cf_, 1) if cf_ and 0 < cf_ < 500 else "-"
        return cap

    def _wait(self, sec):
        end = time.time() + sec
        while self.running and time.time() < end:
            time.sleep(0.1)

    def loop(self):
        cfg = load_settings()
        self.stat.update(msg="Starting...", threat="-", people=0, frame=0, score=0.0)
        try:
            det = Detector(cfg, status=lambda m: self.stat.update(msg=m))
        except Exception as e:
            self.stat["msg"] = "Error: %s" % e
            self.running = False
            log.error("camera %s: %s", self.id, e)
            return
        self.stat.update(img_check=det.img_state, item_check=det.item_state)
        s = str(self.cam.get("source", "0")).strip()
        src = int(s) if s.isdigit() else s
        is_file = isinstance(src, str) and os.path.isfile(src)
        self.stat["src"] = ("Webcam %d" % src) if isinstance(src, int) else ("File: " + os.path.basename(src) if is_file else "Network camera")
        cap, n, fails, fps, tp = None, 0, 0, 0.0, time.time()
        self.t0 = time.time()
        while self.running:
            if cap is None:
                if not self.offline_since:
                    self.stat["msg"] = "Connecting to the camera..."
                cap = self._open(src)
                if cap is None:
                    if isinstance(src, str) and (is_file or not src.lower().startswith(("rtsp", "http", "rtmp", "udp"))):
                        self.stat["msg"] = "Error: could not open %s" % ("the video file" if is_file else "this camera link or file path")
                        break
                    self.offline_since = self.offline_since or time.time()
                    self.stat["msg"] = "Camera not reachable - trying again..."
                    self.jpg = None
                    self._wait(5)
                    continue
                fails = 0
            ok, raw = cap.read()
            if not ok:
                fails += 1
                if is_file:
                    if fails > 3:
                        self.stat["msg"] = "Error: the video file could not be read."
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)          # demo videos play in a loop
                    continue
                if fails > 15:
                    cap.release()
                    cap = None
                    self.offline_since = self.offline_since or time.time()
                    self.stat["msg"] = "Camera signal lost - reconnecting..."
                    self.jpg = None
                    self._wait(2)
                else:
                    time.sleep(0.05)
                continue
            if self.offline_since:
                if self.offline_noted:
                    threading.Thread(target=send_notice, daemon=True, args=(
                        "Camera back online - %s" % self.label, "%s is sending video again (%s)."
                        % (self.label, dt.datetime.now().strftime(TS_FMT)))).start()
                    audit(None, "Camera back online: %s" % self.label)
                self.offline_since, self.offline_noted = None, False
            fails, n = 0, n + 1
            if n % 30 == 1:
                cfg = load_settings()
            try:
                self.frame(raw, n, det, cfg)
            except RuntimeError as e:
                self.stat["msg"] = "Error: %s" % e
                break
            now = time.time()
            fps = fps * 0.9 + (1 / max(now - tp, 1e-3)) * 0.1
            tp = now
            self.stat.update(fps=round(fps, 1), frame=n, msg="Monitoring")
        if cap is not None:
            cap.release()
        self.flush_pending(force=True)
        self.jpg, self.running = None, False
        self.offline_since, self.offline_noted = None, False
        self.stat.update(threat="-", people=0, score=0.0)
        if not self.stat["msg"].startswith("Error"):
            self.stat["msg"] = "Stopped"

    def frame(self, raw, n, det, cfg):
        thr = float(cfg["threshold"])
        blur_on = bool(cfg.get("blur_faces", True))
        Hh, Ww = raw.shape[:2]
        self.stat["res"] = "%dx%d" % (Ww, Hh)
        people, heads = det.process(raw, n, thr)
        suspects = {pi["pid"] for pi in people if pi["level"] == "High"}
        disp = raw.copy()
        if blur_on and suspects:                               # faces are blurred only while someone is flagged
            if n % 2 == 1:
                self._haar = haar_faces(raw)
            anonymise(disp, raw, heads, suspects, self._haar)
        for pi in people:
            draw_person(disp, pi)
        live_stamp(disp, self.cam.get("name") or "Camera %d" % self.id)
        now = time.time()
        if cfg.get("clip_on", True):
            self.buffer(raw, heads, people, now, cfg)
        fresh = [pi for pi in people if pi["pid"] in suspects and now - pi["tr"].alerted >= RESEND_GAP]
        if fresh and now - self.last_alert >= float(cfg["cooldown"]):
            self.last_alert = now
            flagged = [pi for pi in people if pi["pid"] in suspects]
            for pi in flagged:
                pi["tr"].alerted = now
            top = max(flagged, key=lambda pi: pi["tr"].raw)
            snap = raw.copy()
            if blur_on:
                anonymise(snap, raw, heads, suspects, haar_faces(raw))
            for pi in flagged:
                draw_person(snap, pi, skeleton=False)
            when = dt.datetime.now()
            alert_card(snap, when, self.cam.get("name") or "Camera %d" % self.id, self.cam.get("location", ""),
                       top["tr"].raw, avoid=[tuple(map(float, pi["box"])) for pi in flagged], shop=cfg.get("store_name", ""))
            cm, ctx = top["tr"].cues
            cues = "; ".join(cm) + ((" | Ordinary-looking context: " + "; ".join(ctx)) if ctx else "")
            self.raise_alert(snap, n, top["tr"].raw, cues, suspects, cfg, when)
        top_lv = max((pi["level"] for pi in people), key=lambda v: ORDER[v], default="-")
        self.stat.update(people=len(people), threat=top_lv,
                         score=round(max((pi["tr"].shown for pi in people), default=0.0), 2))
        self.jpg = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    # ----- alert clip -----
    def buffer(self, raw, heads, people, now, cfg):
        if now - self._last_buf < 1.0 / CLIP_FPS:
            return
        self._last_buf = now
        jpg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        entry = (now, jpg, dict(heads), {pi["pid"]: tuple(map(float, pi["box"])) for pi in people})
        before = float(cfg.get("clip_before", 4))
        self.pre.append(entry)
        while self.pre and now - self.pre[0][0] > before:
            self.pre.popleft()
        with self.lock:
            for p in self.pending:
                p["frames"].append(entry)
        self.flush_pending()

    def flush_pending(self, force=False):
        now = time.time()
        with self.lock:
            done = [p for p in self.pending if force or now >= p["until"]]
            self.pending = [p for p in self.pending if p not in done]
        for p in done:
            threading.Thread(target=self.finish_clip, args=(p,), daemon=True).start()

    def finish_clip(self, p):
        name = p["name"].replace(".jpg", ".mp4")
        ok = False
        try:
            ok = write_clip(p["frames"], os.path.join(CLIPS, name), p["suspects"], p["blur"], self.cam.get("name") or "Camera")
        except Exception as e:
            log.error("clip failed: %s", e)
        if ok:
            sql("UPDATE events SET clip=? WHERE id=?", (name, p["eid"]))
        if p["mail"]:
            send_event(p["eid"])
        else:
            sql("UPDATE events SET mail=? WHERE id=?", ("Not sent", p["eid"]))

    def raise_alert(self, img, n, conf, cues, suspects, cfg, when=None):
        ts = when or dt.datetime.now()
        name = "cam%d_" % self.id + ts.strftime("%Y%m%d_%H%M%S") + "_f%d.jpg" % n
        cv2.imwrite(os.path.join(CAP, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        mail, clip = bool(cfg.get("auto_mail", True)), bool(cfg.get("clip_on", True))
        status = ("Waiting for the video clip..." if clip else "Sending...") if mail else "Not sent"
        eid = sql("INSERT INTO events(ts,iso,frame,conf,image,mail,cues,cam,cam_id,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (ts.strftime(TS_FMT), ts.isoformat(timespec="seconds"), n, conf, name, status, cues, self.label, self.id, "new"))
        log.info("alert %s on %s conf %.2f", eid, self.label, conf)
        if clip:
            with self.lock:
                self.pending.append(dict(eid=eid, name=name, frames=list(self.pre), suspects=set(suspects),
                                         until=time.time() + float(cfg.get("clip_after", 4)),
                                         blur=bool(cfg.get("blur_faces", True)), mail=mail))
        elif mail:
            threading.Thread(target=send_event, args=(eid,), daemon=True).start()


class Manager:
    def __init__(self):
        self.engines = {}
        self.lock = threading.Lock()
        self.sync()

    def sync(self):
        cams = load_settings()["cameras"]
        with self.lock:
            ids = {int(c["id"]) for c in cams}
            for cid in list(self.engines):
                if cid not in ids:
                    self.engines[cid].stop()
                    del self.engines[cid]
            for c in cams:
                e = self.engines.get(int(c["id"]))
                if e is None:
                    self.engines[int(c["id"])] = CameraEngine(c)
                else:
                    e.cam = dict(c)                 # name/location apply at once; source/size after a restart

    def get(self, cid):
        return self.engines.get(int(cid))

    def start(self, cid=None):
        self.sync()
        for c in load_settings()["cameras"]:
            if (cid is None and c.get("enabled", True)) or (cid is not None and int(c["id"]) == int(cid)):
                self.engines[int(c["id"])].start()

    def stop(self, cid=None):
        for e in list(self.engines.values()):
            if cid is None or e.id == int(cid):
                e.stop()

    def any_running(self):
        return any(e.running for e in self.engines.values())
