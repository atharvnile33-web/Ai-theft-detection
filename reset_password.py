"""Forgot the password? Run reset_password.bat on the shop computer to set a new one."""
import getpass
from werkzeug.security import generate_password_hash
from store import sql, audit

users = sql("SELECT username, role FROM users ORDER BY created")
if not users:
    print("No accounts exist yet. Start the app and create the owner account in the browser.")
    raise SystemExit
print("Accounts:")
for u, r in users:
    print("  %s  (%s)" % (u, "owner" if r == "admin" else "staff"))
name = input("\nUser name to reset: ").strip()
if name not in [u for u, _ in users]:
    print("No account with that name.")
    raise SystemExit
pw = getpass.getpass("New password (at least 6 characters, not shown while typing): ")
if len(pw) < 6 or pw != getpass.getpass("Repeat the new password: "):
    print("Passwords too short or not the same. Nothing was changed.")
    raise SystemExit
sql("UPDATE users SET hash=? WHERE username=?", (generate_password_hash(pw), name))
audit(None, "Password of %s reset on this computer" % name)
print("Done. Sign in with the new password.")
