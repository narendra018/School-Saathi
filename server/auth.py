"""Server-side sign-in: scrypt-hashed passwords, expiring session tokens, lockout after repeated failures."""
import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time

SESSION_HOURS = 8
DEFAULTS = {  # role key: (user id, display name, password)
    "teacher": ("hetal.shah", "Hetal Shah", "Teacher@2026"),
    "principal": ("principal", "R. K. Desai", "Principal@2026"),
    "crc": ("crc.joshi", "M. J. Joshi", "Crc@2026"),
}
_db, _lock, FAILS = None, threading.Lock(), {}


class Locked(Exception):
    def __init__(self, seconds):
        self.seconds = seconds


def _hash(pw, salt):
    return hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def _env_pw(role):
    return os.environ.get(f"SCHOOLSAATHI_{role.upper()}_PASSWORD")


def demo_credentials():
    """Only the untouched default accounts are ever shown on the login page."""
    return {r: {"id": u, "pw": p} for r, (u, _, p) in DEFAULTS.items() if not _env_pw(r)}


def init(path):
    global _db
    _db = sqlite3.connect(path, check_same_thread=False)
    _db.execute("create table if not exists users(username text primary key, role text, name text, salt blob, pw_hash blob)")
    _db.execute("create table if not exists sessions(token_hash text primary key, username text, expires real)")
    if _db.execute("select count(*) from users").fetchone()[0] == 0:
        for role, (user, name, pw) in DEFAULTS.items():
            salt = os.urandom(16)
            _db.execute("insert into users values(?,?,?,?,?)",
                        (user, role, name, salt, _hash(_env_pw(role) or pw, salt)))
    _db.commit()


def login(username, password, role):
    u, now = username.strip().lower(), time.time()
    fails, until = FAILS.get(u, (0, 0.0))
    if until > now:
        raise Locked(int(until - now) + 1)
    with _lock:
        row = _db.execute("select role,name,salt,pw_hash from users where username=?", (u,)).fetchone()
    good = bool(row) and hmac.compare_digest(_hash(password, row[2]), row[3]) and row[0] == role
    if not good:
        fails += 1
        FAILS[u] = (0, now + 30) if fails >= 5 else (fails, 0.0)
        return None
    FAILS.pop(u, None)
    token = secrets.token_urlsafe(32)
    with _lock:
        _db.execute("delete from sessions where expires<?", (now,))
        _db.execute("insert into sessions values(?,?,?)",
                    (hashlib.sha256(token.encode()).hexdigest(), u, now + SESSION_HOURS * 3600))
        _db.commit()
    return token, {"name": row[1], "role": role}


def user_for(token):
    with _lock:
        row = _db.execute("select u.name,u.role,s.expires from sessions s join users u on u.username=s.username where s.token_hash=?",
                          (hashlib.sha256(token.encode()).hexdigest(),)).fetchone()
    if not row or row[2] < time.time():
        return None
    return {"name": row[0], "role": row[1]}


def logout(token):
    with _lock:
        _db.execute("delete from sessions where token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))
        _db.commit()
