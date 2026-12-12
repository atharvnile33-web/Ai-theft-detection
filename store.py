"""Settings, database, users and the activity log."""
import os, json, sqlite3, threading, secrets, datetime as dt, logging
from logging.handlers import RotatingFileHandler

BASE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.join(BASE, "captures")
CLIPS = os.path.join(BASE, "clips")
LOGS = os.path.join(BASE, "logs")
DB = os.path.join(BASE, "events.db")
SETTINGS = os.path.join(BASE, "settings.json")
for _d in (CAP, CLIPS, LOGS):
    os.makedirs(_d, exist_ok=True)

log = logging.getLogger("theft")
if not log.handlers:
    log.setLevel(logging.INFO)
    _h = RotatingFileHandler(os.path.join(LOGS, "app.log"), maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_h)

MAIL_ADDRESS = "atharvnile33@gmail.com"          # every alert is sent here
MAX_CAMERAS = 4
TS_FMT = "%d-%m-%Y %H:%M:%S"

DEFAULTS = {
    "store_name": "", "sender": MAIL_ADDRESS, "app_password": "", "extra_recipients": "",
    "smtp_host": "smtp.gmail.com", "smtp_port": 587, "auto_mail": True,
    "schedule_on": False, "open_time": "09:00", "close_time": "22:00",
    "threshold": 0.6, "cooldown": 20, "model": "pose_lstm",
    "blur_faces": True, "image_check": False, "item_check": False,
    "clip_on": True, "clip_before": 4, "clip_after": 4,
    "retention_days": 30, "summary_on": True, "summary_time": "21:00", "last_summary": "",
    "offline_alert": True, "autostart": False, "lan_access": False,
    "cameras": [{"id": 1, "name": "Camera 1", "location": "", "source": "0", "res": "auto", "enabled": True}],
}
SECRET_FIELDS = ("app_password",)
_lock = threading.Lock()


def clean_pw(p):
    return "".join(str(p).split())


def _migrate(cfg):
    """Older versions had a single camera stored as source / camera / location / res."""
    if "cameras" not in cfg or not isinstance(cfg["cameras"], list) or not cfg["cameras"]:
        cfg["cameras"] = [{"id": 1, "name": cfg.get("camera") or "Camera 1", "location": cfg.get("location", ""),
                           "source": str(cfg.get("source", "0")), "res": cfg.get("res", "auto"), "enabled": True}]
    for k in ("camera", "location", "source", "res"):
        cfg.pop(k, None)
    return cfg


def load_settings():
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    cfg = _migrate(cfg)
    for k in ("telegram_on", "telegram_token", "telegram_chat"):     # Telegram was removed in version 2.1
        cfg.pop(k, None)
    cfg["recipient"] = MAIL_ADDRESS
    cfg["sender"] = str(cfg.get("sender") or MAIL_ADDRESS).strip()
    cfg["app_password"] = clean_pw(cfg.get("app_password", ""))
    return cfg


def save_settings(cfg):
    cfg = {k: v for k, v in cfg.items() if k != "recipient"}
    with _lock:
        tmp = SETTINGS + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, SETTINGS)


def recipients(cfg):
    extra = [a.strip() for a in str(cfg.get("extra_recipients", "")).replace(";", ",").split(",") if "@" in a]
    return [MAIL_ADDRESS] + [a for a in extra if a.lower() != MAIL_ADDRESS]


def cam_label(cam):
    return (cam.get("name") or "Camera %s" % cam.get("id")) + ((" - " + cam["location"]) if cam.get("location") else "")


# ---------- database ----------
def sql(query, args=(), many=False):
    con = sqlite3.connect(DB, timeout=10)
    try:
        cur = con.executemany(query, args) if many else con.execute(query, args)
        con.commit()
        return cur.fetchall() if query.lstrip().upper().startswith("SELECT") else cur.lastrowid
    finally:
        con.close()


def init_db():
    sql("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, "
        "frame INTEGER, conf REAL, image TEXT, mail TEXT)")
    for col in ("cues TEXT", "cam TEXT", "cam_id INTEGER", "iso TEXT", "clip TEXT", "tg TEXT", "mail_tries INTEGER DEFAULT 0",
                "status TEXT DEFAULT 'new'", "reviewer TEXT", "review_ts TEXT", "note TEXT"):
        try:
            sql("ALTER TABLE events ADD COLUMN " + col)
        except sqlite3.OperationalError:
            pass
    sql("UPDATE events SET status='new' WHERE status IS NULL")
    for eid, ts in sql("SELECT id, ts FROM events WHERE iso IS NULL"):
        try:
            sql("UPDATE events SET iso=? WHERE id=?", (dt.datetime.strptime(ts, TS_FMT).isoformat(timespec="seconds"), eid))
        except (TypeError, ValueError):
            pass
    sql("CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, hash TEXT, role TEXT, created TEXT)")
    sql("CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, iso TEXT, user TEXT, action TEXT)")
    sql("CREATE INDEX IF NOT EXISTS ev_iso ON events(iso)")


def audit(user, action):
    sql("INSERT INTO audit(iso,user,action) VALUES(?,?,?)", (dt.datetime.now().isoformat(timespec="seconds"), user or "system", action))
    log.info("%s: %s", user or "system", action)


def secret_key():
    p = os.path.join(BASE, "secret.key")
    try:
        with open(p) as f:
            k = f.read().strip()
            if len(k) >= 32:
                return k
    except OSError:
        pass
    k = secrets.token_hex(32)
    with open(p, "w") as f:
        f.write(k)
    return k


init_db()
