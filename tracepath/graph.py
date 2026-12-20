"""The incident knowledge graph, stored in SQLite.

Nodes: incident, change (release, config, infra, provider, traffic or expiry), service,
team and runbook. Edges:

    incident -[caused_by]-> change -[changed]-> service -[owned_by]-> team
    incident -[affects]-> service
    incident -[resolved_by]-> runbook
    service  -[depends_on]-> service
"""
import json
import sqlite3
import threading


class KnowledgeGraph:
    def __init__(self, graph, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, type TEXT NOT NULL, data TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS edges (src TEXT NOT NULL, rel TEXT NOT NULL, dst TEXT NOT NULL,
                                              PRIMARY KEY (src, rel, dst));
            CREATE INDEX IF NOT EXISTS edges_dst ON edges (dst, rel);
            """
        )
        self._load(graph)

    # ---- loading -----------------------------------------------------------------
    def _load(self, g):
        put = self.put_node
        for t in g["teams"]:
            put("team", t["id"], t)
        for s in g["services"]:
            put("service", s["id"], s)
            self.add_edge(s["id"], "owned_by", s["team"])
            for dep in s.get("depends_on", []):
                self.add_edge(s["id"], "depends_on", dep)
        for r in g["runbooks"]:
            put("runbook", r["id"], {**r, "version": r.get("version", 1)})
        for c in g["changes"]:
            put("change", c["id"], c)
            self.add_edge(c["id"], "changed", c["service"])
        for i in g["incidents"]:
            put("incident", i["id"], i)
            self.add_edge(i["id"], "caused_by", i["change"])
            self.add_edge(i["id"], "resolved_by", i["runbook"])
            self.add_edge(i["id"], "affects", i["service"])
        self.db.commit()

    def put_node(self, type_, id_, data):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO nodes (id, type, data) VALUES (?, ?, ?)",
                            (id_, type_, json.dumps(data)))

    def add_edge(self, src, rel, dst):
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO edges (src, rel, dst) VALUES (?, ?, ?)", (src, rel, dst))

    # ---- reads -------------------------------------------------------------------
    def node(self, id_):
        with self.lock:
            row = self.db.execute("SELECT data FROM nodes WHERE id = ?", (id_,)).fetchone()
        return json.loads(row[0]) if row else None

    def nodes(self, type_):
        with self.lock:
            rows = self.db.execute("SELECT data FROM nodes WHERE type = ? ORDER BY id", (type_,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def out(self, src, rel):
        with self.lock:
            rows = self.db.execute("SELECT dst FROM edges WHERE src = ? AND rel = ? ORDER BY dst", (src, rel)).fetchall()
        return [r[0] for r in rows]

    def into(self, dst, rel):
        with self.lock:
            rows = self.db.execute("SELECT src FROM edges WHERE dst = ? AND rel = ? ORDER BY src", (dst, rel)).fetchall()
        return [r[0] for r in rows]

    def one(self, src, rel):
        found = self.out(src, rel)
        return found[0] if found else None

    def update_runbook(self, runbook):
        with self.lock:
            self.put_node("runbook", runbook["id"], runbook)
            self.db.commit()

    # ---- evidence ----------------------------------------------------------------
    def evidence(self, incident_id):
        """Walk the graph from an incident to everything an on-call engineer needs."""
        inc = self.node(incident_id)
        change = self.node(self.one(incident_id, "caused_by"))
        changed_service = self.node(self.one(change["id"], "changed"))
        page_team = self.node(self.one(changed_service["id"], "owned_by"))
        affected = self.node(self.one(incident_id, "affects"))
        affected_team = self.node(self.one(affected["id"], "owned_by"))
        runbook = self.node(self.one(incident_id, "resolved_by"))
        return {
            "incident": inc,
            "change": change,
            "changed_service": changed_service,
            "page_team": page_team,
            "affected_service": affected,
            "affected_team": affected_team,
            "runbook": runbook,
            "path": [
                {"id": inc["id"], "type": "incident", "label": inc["title"]},
                {"id": change["id"], "type": "change", "label": f"{change['kind']} {change['label']}"},
                {"id": page_team["id"], "type": "team", "label": page_team["name"]},
                {"id": runbook["id"], "type": "runbook", "label": runbook["title"]},
            ],
        }
