"""Runbook source of truth for the ingestion service: versioned rows in SQLite."""
import json
import os
import sqlite3
import threading


class RunbookStore:
    def __init__(self, path, seed_graph):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS runbooks (id TEXT PRIMARY KEY, version INTEGER, "
                        "title TEXT, use_when TEXT, steps TEXT)")
        if not self.db.execute("SELECT 1 FROM runbooks LIMIT 1").fetchone():
            for rb in seed_graph["runbooks"]:
                self.db.execute("INSERT INTO runbooks VALUES (?, 1, ?, ?, ?)",
                                (rb["id"], rb["title"], rb["use_when"], json.dumps(rb["steps"])))
            self.db.commit()

    @staticmethod
    def _row(r):
        return {"id": r[0], "version": r[1], "title": r[2], "use_when": r[3], "steps": json.loads(r[4])}

    def all(self):
        with self.lock:
            return [self._row(r) for r in self.db.execute("SELECT * FROM runbooks ORDER BY id")]

    def get(self, rid):
        with self.lock:
            r = self.db.execute("SELECT * FROM runbooks WHERE id = ?", (rid,)).fetchone()
        return self._row(r) if r else None

    def update(self, rid, changes):
        with self.lock:
            r = self.db.execute("SELECT * FROM runbooks WHERE id = ?", (rid,)).fetchone()
            if not r:
                return None
            rb = self._row(r)
            rb.update({k: v for k, v in changes.items() if k in ("title", "use_when", "steps")})
            rb["version"] += 1
            self.db.execute("UPDATE runbooks SET version = ?, title = ?, use_when = ?, steps = ? WHERE id = ?",
                            (rb["version"], rb["title"], rb["use_when"], json.dumps(rb["steps"]), rid))
            self.db.commit()
            return rb
