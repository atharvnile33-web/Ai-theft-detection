"""Email alerts through Gmail (SMTP). Plain text and a formatted HTML version with the photo inside the mail."""
import os, ssl, time, socket, smtplib
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from store import recipients, clean_pw, log

MAX_ATTACH = 18 * 1024 * 1024        # Gmail refuses mails above 25 MB; stay well below


# ---------- e-mail ----------
def build_message(cfg, subject, body, files=(), html=None, inline=None):
    """html may contain {cid} where the inline photo (a jpeg path) is shown."""
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = cfg["sender"], ", ".join(recipients(cfg)), subject
    m["Date"], m["Message-ID"] = formatdate(localtime=True), make_msgid()
    m.set_content(body)
    if html:
        cid = make_msgid()
        m.add_alternative(html.replace("{cid}", cid[1:-1]), subtype="html")
        if inline and os.path.exists(inline):
            with open(inline, "rb") as f:
                m.get_payload()[1].add_related(f.read(), "image", "jpeg", cid=cid)
    total = 0
    for path in files:
        if not path or not os.path.exists(path):
            continue
        size = os.path.getsize(path)
        if total + size > MAX_ATTACH:
            continue
        total += size
        ext = os.path.splitext(path)[1].lower()
        main, sub = ("video", "mp4") if ext == ".mp4" else ("text", "csv") if ext == ".csv" else ("image", "jpeg")
        with open(path, "rb") as f:
            m.add_attachment(f.read(), maintype=main, subtype=sub, filename=os.path.basename(path))
    return m


def _deliver(msg, cfg, port, use_ssl):
    host, srv = cfg["smtp_host"], None
    ctx = ssl.create_default_context()
    try:
        if use_ssl:
            srv = smtplib.SMTP_SSL(host, port, timeout=30, context=ctx)
        else:
            srv = smtplib.SMTP(host, port, timeout=30)
            srv.ehlo()
            srv.starttls(context=ctx)
            srv.ehlo()
        srv.login(cfg["sender"], clean_pw(cfg["app_password"]))
        srv.send_message(msg)
        srv.quit()
    finally:
        try:
            srv and srv.close()
        except Exception:
            pass


def send_mail(cfg, subject, body, files=(), tries=2, html=None, inline=None):
    if not cfg["app_password"]:
        raise ValueError("Email is not set up yet. Open the Control panel, paste the Gmail app password and press Save.")
    msg = build_message(cfg, subject, body, files, html, inline)
    port = int(cfg["smtp_port"])
    routes = [(port, port == 465)]
    if cfg["smtp_host"].endswith("gmail.com"):            # Gmail works on both ports; try the other if one is blocked
        routes.append((587, False) if port == 465 else (465, True))
    last = None
    for attempt in range(tries):
        for p, use_ssl in routes:
            try:
                _deliver(msg, cfg, p, use_ssl)
                return
            except (smtplib.SMTPAuthenticationError, smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused):
                raise
            except (smtplib.SMTPException, OSError) as e:
                last = e
        if attempt + 1 < tries:
            time.sleep(3)
    raise last


def explain(e):
    if isinstance(e, ValueError):
        return str(e)
    if isinstance(e, smtplib.SMTPAuthenticationError):
        return ("Gmail rejected the login. Turn on 2-Step Verification for the sender Gmail, create an App password "
                "(16 letters) and paste it in the Control panel. The normal Gmail password does not work.")
    if isinstance(e, (smtplib.SMTPRecipientsRefused, smtplib.SMTPSenderRefused)):
        return "Gmail refused an email address. Check the sender Gmail and the extra addresses."
    if isinstance(e, socket.gaierror):
        return "No internet connection (could not find the mail server)."
    if isinstance(e, ssl.SSLError):
        return "Secure connection to Gmail failed. An antivirus or firewall may be intercepting it."
    if isinstance(e, (TimeoutError, ConnectionError, smtplib.SMTPServerDisconnected)):
        return "Could not connect to Gmail on ports 587 or 465. Check the internet connection, firewall or antivirus."
    return "Could not send: %s" % e


def retryable(e):
    """Network trouble can be retried later; a wrong password or address cannot."""
    return not isinstance(e, (ValueError, smtplib.SMTPAuthenticationError, smtplib.SMTPRecipientsRefused,
                              smtplib.SMTPSenderRefused))
