"""Shared school records, saved as one versioned JSON document (optimistic concurrency)."""
import json
import sqlite3
import threading
import time


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("create table if not exists state(key text primary key, value text, version integer, updated real)")
        self.db.commit()

    def get(self, key):
        with self.lock:
            row = self.db.execute("select value,version from state where key=?", (key,)).fetchone()
        return (json.loads(row[0]), row[1]) if row else (None, 0)

    def put(self, key, value, expected):
        """Save only if the caller saw the latest version. Returns the new version, or None on conflict."""
        with self.lock:
            row = self.db.execute("select version from state where key=?", (key,)).fetchone()
            cur = row[0] if row else 0
            if cur != expected:
                return None
            blob = json.dumps(value, separators=(",", ":"))
            if row:
                self.db.execute("update state set value=?,version=?,updated=? where key=?", (blob, cur + 1, time.time(), key))
            else:
                self.db.execute("insert into state values(?,?,?,?)", (key, blob, 1, time.time()))
            self.db.commit()
            return cur + 1

    def reset(self, key):
        with self.lock:
            self.db.execute("delete from state where key=?", (key,))
            self.db.commit()
