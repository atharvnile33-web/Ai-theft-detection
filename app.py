"""Retail Theft Detection System - real-time theft detection from video.
Run:  python app.py      then open http://127.0.0.1:5000
Atharv
"""
import os, io, csv, time, shutil, socket, zipfile, tempfile, threading, webbrowser, datetime as dt
from functools import wraps

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory, send_file, session, redirect, after_this_request
from werkzeug.security import generate_password_hash, check_password_hash

from store import (BASE, DB as DB_PATH, CAP, CLIPS, MAIL_ADDRESS, MAX_CAMERAS, TS_FMT, SECRET_FIELDS, load_settings, save_settings,
                   clean_pw, sql, audit, secret_key, cam_label, recipients, log)
from notify import send_mail, explain
from engine import Manager, send_event, send_notice

VERSION = "2.3"
mgr = Manager()
app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config.update(SECRET_KEY=secret_key(), SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict",
                  PERMANENT_SESSION_LIFETIME=dt.timedelta(hours=12))
_fails = {}          # ip -> (failed logins, locked until)


# ---------- login ----------
def users_exist():
    return bool(sql("SELECT COUNT(*) FROM users")[0][0])


def current():
    u = session.get("user")
    if not u:
        return None
    r = sql("SELECT username, role FROM users WHERE username=?", (u,))
    return dict(name=r[0][0], role=r[0][1]) if r else None


def need(role=None):
    def deco(f):
        @wraps(f)
        def inner(*a, **k):
            u = current()
            if not u:
                return jsonify(ok=False, msg="Please sign in again.", login=True), 401
            if role == "admin" and u["role"] != "admin":
                return jsonify(ok=False, msg="Only the owner (admin) account can do this."), 403
            return f(*a, **k)
        return inner
    return deco


def who():
    u = current()
    return u["name"] if u else None


@app.route("/")
def index():
    if not current():
        return redirect("/login")
    return app.send_static_file("index.html")


@app.route("/login")
def login_page():
    return app.send_static_file("login.html")


@app.get("/api/auth")
def api_auth():
    u = current()
    return jsonify(setup=not users_exist(), user=u["name"] if u else None, role=u["role"] if u else None)


def _check_pw(p):
    return len(p) >= 6


@app.post("/api/setup")
def api_setup():
    if users_exist():
        return jsonify(ok=False, msg="The owner account already exists. Please sign in."), 400
    d = request.get_json(force=True)
    name, pw = str(d.get("username", "")).strip(), str(d.get("password", ""))
    if not name or not _check_pw(pw):
        return jsonify(ok=False, msg="Enter a user name and a password of at least 6 characters."), 400
    sql("INSERT INTO users VALUES(?,?,?,?)", (name, generate_password_hash(pw), "admin", dt.datetime.now().isoformat(timespec="seconds")))
    session.permanent, session["user"] = True, name
    audit(name, "Created the owner account")
    return jsonify(ok=True)


@app.post("/api/login")
def api_login():
    ip = request.remote_addr or "-"
    n, until = _fails.get(ip, (0, 0))
    if time.time() < until:
        return jsonify(ok=False, msg="Too many wrong attempts. Wait %d seconds." % int(until - time.time())), 429
    d = request.get_json(force=True)
    name, pw = str(d.get("username", "")).strip(), str(d.get("password", ""))
    r = sql("SELECT hash FROM users WHERE username=?", (name,))
    if not r or not check_password_hash(r[0][0], pw):
        n += 1
        _fails[ip] = (0, time.time() + 60) if n >= 5 else (n, 0)      # 5 wrong tries: locked for a minute
        audit(name or "?", "Failed sign-in from %s" % ip)
        return jsonify(ok=False, msg="Wrong user name or password."), 401
    _fails.pop(ip, None)
    session.permanent, session["user"] = True, name
    audit(name, "Signed in from %s" % ip)
    return jsonify(ok=True)


@app.post("/api/logout")
def api_logout():
    u = who()
    session.clear()
    if u:
        audit(u, "Signed out")
    return jsonify(ok=True)


@app.post("/api/password")
@need()
def api_password():
    d = request.get_json(force=True)
    r = sql("SELECT hash FROM users WHERE username=?", (who(),))
    if not check_password_hash(r[0][0], str(d.get("old", ""))):
        return jsonify(ok=False, msg="The current password is wrong.")
    if not _check_pw(str(d.get("new", ""))):
        return jsonify(ok=False, msg="The new password needs at least 6 characters.")
    sql("UPDATE users SET hash=? WHERE username=?", (generate_password_hash(d["new"]), who()))
    audit(who(), "Changed own password")
    return jsonify(ok=True, msg="Password changed.")


@app.get("/api/users")
@need("admin")
def api_users():
    return jsonify([dict(name=r[0], role=r[1], created=r[2]) for r in sql("SELECT username, role, created FROM users ORDER BY created")])


@app.post("/api/users")
@need("admin")
def api_users_add():
    d = request.get_json(force=True)
    name, pw, role = str(d.get("username", "")).strip(), str(d.get("password", "")), d.get("role", "staff")
    if role not in ("admin", "staff") or not name or not _check_pw(pw):
        return jsonify(ok=False, msg="Enter a user name and a password of at least 6 characters.")
    if sql("SELECT 1 FROM users WHERE username=?", (name,)):
        return jsonify(ok=False, msg="That user name is already used.")
    sql("INSERT INTO users VALUES(?,?,?,?)", (name, generate_password_hash(pw), role, dt.datetime.now().isoformat(timespec="seconds")))
    audit(who(), "Added user %s (%s)" % (name, role))
    return jsonify(ok=True, msg="User added.")


@app.delete("/api/users/<name>")
@need("admin")
def api_users_del(name):
    if name == who():
        return jsonify(ok=False, msg="You cannot remove your own account.")
    if sql("SELECT role FROM users WHERE username=?", (name,)) == [("admin",)] and \
            sql("SELECT COUNT(*) FROM users WHERE role='admin'")[0][0] <= 1:
        return jsonify(ok=False, msg="At least one owner account must remain.")
    sql("DELETE FROM users WHERE username=?", (name,))
    audit(who(), "Removed user %s" % name)
    return jsonify(ok=True)


# ---------- video ----------
@app.route("/video/<int:cid>")
@need()
def video(cid):
    e = mgr.get(cid)
    if e is None:
        return "", 404

    def gen():
        last = None
        while e.running or e.jpg:
            j = e.jpg
            if j and j is not last:
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            time.sleep(0.04)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/captures/<path:name>")
@need()
def captures(name):
    return send_from_directory(CAP, name)


@app.route("/clips/<path:name>")
@need()
def clips(name):
    return send_from_directory(CLIPS, name, as_attachment=request.args.get("dl") == "1")


@app.post("/api/start")
@app.post("/api/start/<int:cid>")
@need()
def api_start(cid=None):
    mgr.start(cid)
    audit(who(), "Started %s" % ("all cameras" if cid is None else "camera %d" % cid))
    return jsonify(ok=True)


@app.post("/api/stop")
@app.post("/api/stop/<int:cid>")
@need()
def api_stop(cid=None):
    mgr.stop(cid)
    audit(who(), "Stopped %s" % ("all cameras" if cid is None else "camera %d" % cid))
    return jsonify(ok=True)


@app.get("/api/snapshot/<int:cid>")
@need()
def api_snapshot(cid):
    e = mgr.get(cid)
    if not e or not e.jpg:
        return jsonify(ok=False, msg="The camera is not running."), 409
    name = "snapshot_cam%d_%s.jpg" % (cid, dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    return Response(e.jpg, mimetype="image/jpeg", headers={"Content-Disposition": "attachment; filename=" + name})


# ---------- status ----------
def today_iso():
    return dt.date.today().isoformat()


@app.get("/api/status")
@need()
def api_status():
    cfg = load_settings()
    t = today_iso()
    n, avg = sql("SELECT COUNT(*), AVG(conf) FROM events WHERE iso >= ?", (t,))[0]
    pend = sql("SELECT COUNT(*) FROM events WHERE status='new'")[0][0]
    rows = sql("SELECT id,ts,frame,conf,mail,cam,cam_id FROM events ORDER BY id DESC LIMIT 1")
    last = dict(zip(("id", "ts", "frame", "conf", "mail", "cam", "cam_id"), rows[0])) if rows else None
    if last:
        last["conf"] = round(last["conf"], 2)
    cams = []
    for c in cfg["cameras"]:
        e = mgr.get(c["id"])
        st = dict(e.stat) if e else {}
        cams.append(dict(id=c["id"], label=cam_label(c), name=c.get("name"), enabled=c.get("enabled", True),
                         running=bool(e and e.running), live=bool(e and e.running and e.jpg),
                         uptime=int(time.time() - e.t0) if e and e.running and e.t0 else 0, **st))
    return jsonify(cameras=cams, alerts=n, pending=pend, avg_conf=round(avg, 2) if avg else 0,
                   mail_ready=bool(cfg["app_password"]), recipient=MAIL_ADDRESS, schedule=_schedule_text(cfg),
                   threshold=cfg["threshold"], last=last, now=dt.datetime.now().strftime(TS_FMT), user=who(), role=current()["role"], version=VERSION)


@app.get("/api/health")
def api_health():
    return jsonify(ok=True, version=VERSION, cameras_running=sum(e.running for e in mgr.engines.values()))


# ---------- settings ----------
@app.get("/api/settings")
@need()
def api_settings_get():
    cfg = load_settings()
    for k in SECRET_FIELDS:
        cfg["has_" + k] = bool(cfg.pop(k, ""))
    return jsonify(cfg)


def _clean_cameras(items):
    out, used = [], set()
    for c in list(items)[:MAX_CAMERAS]:
        try:
            cid = int(c.get("id") or 0)
        except (TypeError, ValueError):
            cid = 0
        if cid <= 0 or cid in used:
            cid = max(used | {0}) + 1
            while cid in used:
                cid += 1
        used.add(cid)
        out.append(dict(id=cid, name=str(c.get("name") or "Camera %d" % cid).strip()[:40],
                        location=str(c.get("location", "")).strip()[:60], source=str(c.get("source", "0")).strip() or "0",
                        res=str(c.get("res", "auto")), enabled=bool(c.get("enabled", True))))
    return out or [dict(id=1, name="Camera 1", location="", source="0", res="auto", enabled=True)]


@app.post("/api/settings")
@need("admin")
def api_settings_post():
    data, cfg = request.get_json(force=True), load_settings()
    for k in ("store_name", "sender", "smtp_host", "model", "extra_recipients", "summary_time", "open_time", "close_time"):
        if k in data:
            cfg[k] = str(data[k]).strip()
    for k in ("auto_mail", "blur_faces", "image_check", "item_check", "clip_on", "summary_on", "offline_alert",
              "autostart", "lan_access", "schedule_on"):
        if k in data:
            cfg[k] = bool(data[k])
    if data.get("app_password"):
        cfg["app_password"] = clean_pw(data["app_password"])
    num = {"smtp_port": (int, 1, 65535), "threshold": (float, 0.5, 0.95), "cooldown": (float, 5, 3600),
           "clip_before": (float, 1, 10), "clip_after": (float, 1, 10), "retention_days": (int, 0, 3650)}
    for k, (typ, lo, hi) in num.items():
        if k in data and str(data[k]).strip() != "":
            try:
                cfg[k] = min(hi, max(lo, typ(float(data[k]))))
            except ValueError:
                pass
    for k, d in (("summary_time", "21:00"), ("open_time", "09:00"), ("close_time", "22:00")):
        try:
            dt.datetime.strptime(cfg[k], "%H:%M")
        except ValueError:
            cfg[k] = d
    if "cameras" in data:
        cfg["cameras"] = _clean_cameras(data["cameras"])
    save_settings(cfg)
    mgr.sync()
    audit(who(), "Changed settings")
    return jsonify(ok=True)


def _test_photo():
    path = os.path.join(CAP, "test_photo.jpg")
    live = next((e.jpg for e in mgr.engines.values() if e.jpg), None)
    if live:
        with open(path, "wb") as f:
            f.write(live)
    else:
        img = np.full((360, 480, 3), (74, 62, 52), np.uint8)
        cv2.putText(img, "Test photo", (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (230, 230, 230), 2)
        cv2.imwrite(path, img)
    return path


@app.post("/api/test-mail")
@need("admin")
def api_test_mail():
    cfg = load_settings()
    try:
        body = ("This is a test message with a photo attached. Email alerts are working.\n\nAlerts go to: %s"
                % ", ".join(recipients(cfg)))
        send_mail(cfg, "Test email - Retail Theft Detection System", body, [_test_photo()], tries=1)
        return jsonify(ok=True, msg="Test email sent to %s. Check the inbox and the spam folder." % ", ".join(recipients(cfg)))
    except Exception as e:
        return jsonify(ok=False, msg=explain(e))


@app.get("/api/cameras-scan")
@need("admin")
def api_cameras_scan():
    busy = {int(e.cam["source"]) for e in mgr.engines.values() if e.running and str(e.cam.get("source", "")).isdigit()}
    cams = []
    for i in range(6):
        if i in busy:
            cams.append(dict(index=i, res="in use"))
            continue
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
        try:
            if c.isOpened():
                ok, fr = c.read()
                if ok:
                    cams.append(dict(index=i, res="%dx%d" % (fr.shape[1], fr.shape[0])))
        finally:
            c.release()
    return jsonify(ok=True, cams=cams, msg="" if cams else "No camera was found. Check that it is plugged in and not used by another app.")


@app.get("/api/network")
@need()
def api_network():
    ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        pass
    return jsonify(lan_url="http://%s:5000" % ip, lan_on=bool(load_settings().get("lan_access")), active=HOST != "127.0.0.1")


# ---------- alerts ----------
EV_COLS = ("id", "ts", "iso", "frame", "conf", "image", "mail", "cues", "cam", "cam_id", "clip", "status", "reviewer", "review_ts", "note")


def _filtered(limit=None):
    q, a = "SELECT " + ",".join(EV_COLS) + " FROM events WHERE 1=1", []
    f, t = request.args.get("from"), request.args.get("to")
    if f:
        q, a = q + " AND iso >= ?", a + [f]
    if t:
        q, a = q + " AND iso < ?", a + [(dt.date.fromisoformat(t) + dt.timedelta(days=1)).isoformat()]
    if request.args.get("cam"):
        q, a = q + " AND cam_id = ?", a + [int(request.args["cam"])]
    if request.args.get("status"):
        q, a = q + " AND status = ?", a + [request.args["status"]]
    q += " ORDER BY id DESC"
    if limit:
        q += " LIMIT %d" % limit
    out = []
    for r in sql(q, a):
        d = dict(zip(EV_COLS, r))
        d["conf"] = round(d["conf"] or 0, 2)
        for k in ("cues", "cam", "clip", "reviewer", "review_ts", "note", "image"):
            d[k] = d[k] or ""
        if d["image"] and not os.path.exists(os.path.join(CAP, d["image"])):
            d["image"] = ""
        if d["clip"] and not os.path.exists(os.path.join(CLIPS, d["clip"])):
            d["clip"] = ""
        out.append(d)
    return out


@app.get("/api/events")
@need()
def api_events():
    try:
        lim = min(500, int(request.args.get("limit", 50)))
        return jsonify(_filtered(lim))
    except ValueError:
        return jsonify([])


@app.get("/api/events.csv")
@need()
def api_events_csv():
    rows = _filtered()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Alert id", "Time", "Camera / location", "Confidence", "Review", "Reviewed by", "Reviewed at", "Note",
                "Email", "Photo", "Clip", "Pose cues"])
    lab = {"new": "Not reviewed", "confirmed": "Confirmed theft", "false_alarm": "False alarm"}
    for d in rows:
        w.writerow([d["id"], d["ts"], d["cam"], d["conf"], lab.get(d["status"], d["status"]), d["reviewer"], d["review_ts"],
                    d["note"], d["mail"], d["image"], d["clip"], d["cues"]])
    audit(who(), "Exported %d alerts to CSV" % len(rows))
    name = "alerts_%s.csv" % dt.datetime.now().strftime("%Y%m%d_%H%M")
    return Response("﻿" + buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=" + name})


@app.post("/api/events/delete")
@need("admin")
def api_events_delete():
    """Delete alerts (record + photo + clip), or only their clips. Also: every alert marked False alarm."""
    d = request.get_json(force=True)
    only_clip = d.get("what") == "clip"
    ids = [int(i) for i in d.get("ids", []) if str(i).isdigit()]
    if d.get("false_alarms"):
        ids += [r[0] for r in sql("SELECT id FROM events WHERE status='false_alarm'")]
    files = 0
    for eid in set(ids):
        r = sql("SELECT image, clip FROM events WHERE id=?", (eid,))
        if not r:
            continue
        img, clip = r[0]
        for folder, name in (((CLIPS, clip),) if only_clip else ((CAP, img), (CLIPS, clip))):
            p = os.path.join(folder, name or "")
            if name and os.path.isfile(p):
                try:
                    os.remove(p)
                    files += 1
                except OSError:
                    pass
        if only_clip:
            sql("UPDATE events SET clip='' WHERE id=?", (eid,))
        else:
            sql("DELETE FROM events WHERE id=?", (eid,))
    n = len(set(ids))
    if n:
        audit(who(), "Deleted %s of %d alert%s" % ("the clip" if only_clip else "everything", n, "" if n == 1 else "s"))
    return jsonify(ok=True, count=n, files=files)


@app.post("/api/review/<int:eid>")
@need()
def api_review(eid):
    d = request.get_json(force=True)
    st = d.get("status")
    if st not in ("new", "confirmed", "false_alarm"):
        return jsonify(ok=False), 400
    sql("UPDATE events SET status=?, reviewer=?, review_ts=?, note=? WHERE id=?",
        (st, who() if st != "new" else "", dt.datetime.now().strftime(TS_FMT) if st != "new" else "", str(d.get("note", ""))[:300], eid))
    audit(who(), "Marked alert %d as %s" % (eid, {"new": "not reviewed", "confirmed": "confirmed", "false_alarm": "false alarm"}[st]))
    return jsonify(ok=True)


@app.post("/api/resend/<int:eid>")
@need()
def api_resend(eid):
    if not sql("SELECT 1 FROM events WHERE id=?", (eid,)):
        return jsonify(ok=False)
    sql("UPDATE events SET mail=?, mail_tries=0 WHERE id=?", ("Sending...", eid))
    threading.Thread(target=send_event, args=(eid,), daemon=True).start()
    audit(who(), "Sent alert %d again" % eid)
    return jsonify(ok=True)


@app.get("/api/report")
@need()
def api_report():
    days = 14
    start = (dt.date.today() - dt.timedelta(days=days - 1)).isoformat()
    rows = sql("SELECT substr(iso,1,10), substr(iso,12,2), status, cam FROM events WHERE iso >= ?", (start,))
    by_day = {(dt.date.today() - dt.timedelta(days=i)).isoformat(): 0 for i in range(days)}
    by_hour, by_cam, st = [0] * 24, {}, {"new": 0, "confirmed": 0, "false_alarm": 0}
    for d, h, s, c in rows:
        if d in by_day:
            by_day[d] += 1
        try:
            by_hour[int(h)] += 1
        except (TypeError, ValueError):
            pass
        by_cam[c or "-"] = by_cam.get(c or "-", 0) + 1
        st[s or "new"] = st.get(s or "new", 0) + 1
    reviewed = st["confirmed"] + st["false_alarm"]
    return jsonify(days=sorted(by_day.items()), hours=by_hour, cams=sorted(by_cam.items(), key=lambda x: -x[1]), status=st,
                   precision=round(st["confirmed"] / reviewed, 2) if reviewed else None, total=len(rows))


@app.get("/api/audit")
@need("admin")
def api_audit():
    return jsonify([dict(iso=r[0], user=r[1], action=r[2]) for r in sql("SELECT iso,user,action FROM audit ORDER BY id DESC LIMIT 100")])


@app.get("/notice")
@need()
def notice():
    return app.send_static_file("notice.html")


# ---------- shop hours ----------
def in_hours(cfg, now=None):
    t = (now or dt.datetime.now()).strftime("%H:%M")
    o, c = cfg.get("open_time", "09:00"), cfg.get("close_time", "22:00")
    return o <= t < c if o <= c else (t >= o or t < c)          # also works for shops open past midnight


def _schedule_text(cfg):
    if not cfg.get("schedule_on"):
        return ""
    return "Shop hours %s - %s (%s)" % (cfg["open_time"], cfg["close_time"], "open now" if in_hours(cfg) else "closed now")


# ---------- storage, backup ----------
def _size(folder):
    files = [os.path.join(folder, f) for f in os.listdir(folder)]
    return len(files), sum(os.path.getsize(f) for f in files if os.path.isfile(f))


@app.get("/api/storage")
@need()
def api_storage():
    pn, ps = _size(CAP)
    cn, cs = _size(CLIPS)
    du = shutil.disk_usage(BASE)
    return jsonify(photos=pn, photo_mb=round(ps / 1e6, 1), clips=cn, clip_mb=round(cs / 1e6, 1),
                   free_gb=round(du.free / 1e9, 1), total_gb=round(du.total / 1e9, 1),
                   alerts=sql("SELECT COUNT(*) FROM events")[0][0])


@app.get("/api/backup")
@need("admin")
def api_backup():
    """Zip of the alert history, photos and clips (no passwords inside)."""
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(DB_PATH, "events.db")
        cfg = {k: v for k, v in load_settings().items() if k not in SECRET_FIELDS}
        z.writestr("settings_without_passwords.json", __import__("json").dumps(cfg, indent=2))
        for folder, arc in ((CAP, "captures"), (CLIPS, "clips")):
            for f in os.listdir(folder):
                p = os.path.join(folder, f)
                if os.path.isfile(p):
                    z.write(p, arc + "/" + f, compress_type=zipfile.ZIP_STORED)

    @after_this_request
    def _rm(resp):
        threading.Timer(60, lambda: os.path.exists(tmp) and os.remove(tmp)).start()
        return resp
    audit(who(), "Downloaded a backup")
    return send_file(tmp, as_attachment=True, download_name="theft_detection_backup_%s.zip" % dt.datetime.now().strftime("%Y%m%d_%H%M"))


# ---------- housekeeping: old files, low disk, camera offline notices, daily summary ----------
def cleanup(cfg):
    days, removed = int(cfg.get("retention_days", 30)), 0
    if days > 0:
        limit = time.time() - days * 86400
        for folder, col in ((CAP, "image"), (CLIPS, "clip")):
            for f in os.listdir(folder):
                p = os.path.join(folder, f)
                if f != "test_photo.jpg" and os.path.isfile(p) and os.path.getmtime(p) < limit:
                    os.remove(p)
                    sql("UPDATE events SET %s='' WHERE %s=?" % (col, col), (f,))
                    removed += 1
    free = shutil.disk_usage(BASE).free
    if free < 1 << 30:                       # under 1 GB free: delete the oldest clips, then photos
        files = sorted((os.path.getmtime(os.path.join(d, f)), d, f) for d in (CLIPS, CAP) for f in os.listdir(d))
        for _, d, f in files:
            if shutil.disk_usage(BASE).free > 3 << 29:
                break
            os.remove(os.path.join(d, f))
            removed += 1
        log.warning("low disk space, removed old files")
    if removed:
        audit(None, "Deleted %d old photo/clip files (keep for %d days)" % (removed, days))


def daily_summary(day):
    rows = sql("SELECT cam, status, conf FROM events WHERE iso >= ? AND iso < ?",
               (day.isoformat(), (day + dt.timedelta(days=1)).isoformat()))
    cams = {}
    for c, s, _ in rows:
        k = cams.setdefault(c or "-", {"new": 0, "confirmed": 0, "false_alarm": 0})
        k[s or "new"] = k.get(s or "new", 0) + 1
    off = sql("SELECT COUNT(*) FROM audit WHERE iso >= ? AND iso < ? AND action LIKE 'Camera offline%'",
              (day.isoformat(), (day + dt.timedelta(days=1)).isoformat()))[0][0]
    lines = ["Daily summary for %s" % day.strftime("%d-%m-%Y"), "", "Alerts: %d" % len(rows)]
    for c, k in cams.items():
        lines.append("  %s: %d (confirmed %d, false alarm %d, not reviewed %d)"
                     % (c, sum(k.values()), k["confirmed"], k["false_alarm"], k["new"]))
    lines += ["Camera offline events: %d" % off, "",
              "Not reviewed alerts can be checked in the Control panel > Alert history.", "- Retail Theft Detection System"]
    return "\n".join(lines)


def retry_mail(cfg):
    """Alerts whose email failed because of the network are sent again (up to 6 times within a day).
    Alerts left half-way when the app was closed are sent too."""
    if not cfg.get("app_password"):
        return
    since = (dt.datetime.now() - dt.timedelta(days=1)).isoformat(timespec="seconds")
    old = (dt.datetime.now() - dt.timedelta(minutes=3)).isoformat(timespec="seconds")
    rows = sql("SELECT id FROM events WHERE iso >= ? AND COALESCE(mail_tries,0) < 6 AND ("
               "mail LIKE '%Will try again automatically.' OR ((mail LIKE 'Waiting%' OR mail = 'Sending...') AND iso < ?))",
               (since, old))
    for (eid,) in rows:
        send_event(eid)


def housekeeping():
    last_clean = last_retry = 0
    was_open = None
    while True:
        try:
            cfg = load_settings()
            now = time.time()
            if now - last_retry > 120:
                last_retry = now
                retry_mail(cfg)
            if cfg.get("schedule_on"):                   # start at opening time, stop at closing time
                is_open = in_hours(cfg)
                if is_open != was_open:
                    if is_open and not mgr.any_running():
                        mgr.start()
                        audit(None, "Shop hours: cameras started (%s)" % cfg["open_time"])
                    elif not is_open and mgr.any_running():
                        mgr.stop()
                        audit(None, "Shop hours: cameras stopped (%s)" % cfg["close_time"])
                    was_open = is_open
            else:
                was_open = None
            if now - last_clean > 3600:
                last_clean = now
                cleanup(cfg)
            for e in list(mgr.engines.values()):
                if e.running and e.offline_since and not e.offline_noted and now - e.offline_since > 60:
                    e.offline_noted = True
                    audit(None, "Camera offline: %s" % e.label)
                    if cfg.get("offline_alert", True):
                        send_notice("Camera offline - %s" % e.label, "%s has not sent video since %s. Check the cable, power "
                                    "or network." % (e.label, dt.datetime.fromtimestamp(e.offline_since).strftime(TS_FMT)))
            today = dt.date.today()
            if cfg.get("summary_on") and cfg.get("last_summary") != today.isoformat() and \
                    dt.datetime.now().strftime("%H:%M") >= cfg.get("summary_time", "21:00"):
                cfg["last_summary"] = today.isoformat()
                save_settings({k: v for k, v in cfg.items()})
                send_notice("Daily summary - %s" % (cfg.get("store_name") or "Retail Theft Detection"), daily_summary(today))
        except Exception as ex:
            log.error("housekeeping: %s", ex)
        time.sleep(20)


HOST = "0.0.0.0" if load_settings().get("lan_access") else "127.0.0.1"

if __name__ == "__main__":
    threading.Thread(target=housekeeping, daemon=True).start()
    audit(None, "Application started (version %s)" % VERSION)
    if load_settings().get("autostart"):
        mgr.start()
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    try:
        from waitress import serve
        print("Running on http://127.0.0.1:5000" + ("  (also open on the shop network)" if HOST != "127.0.0.1" else ""))
        serve(app, host=HOST, port=5000, threads=24, channel_timeout=30)
    except ImportError:
        app.run(host=HOST, port=5000, threaded=True)
