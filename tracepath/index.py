"""Full-text search over incidents and runbooks.

Uses SQLite FTS5 with BM25 ranking. If the SQLite build has no FTS5 (some embedded
builds), a pure-Python index computes the same BM25 formula FTS5 uses, so rankings match.
"""
import math
import sqlite3
import threading

from .text import index_terms

TITLE_WEIGHT, BODY_WEIGHT = 2.0, 1.0
K1, B = 1.2, 0.75


def fts5_available():
    try:
        con = sqlite3.connect(":memory:")
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        con.close()
        return True
    except sqlite3.OperationalError:
        return False


def incident_document(inc, change, service):
    body = " ".join([inc["symptoms"], inc["error"], inc["service"], service["description"],
                     change["label"], change["summary"]])
    return inc["title"], body


def runbook_document(rb):
    return rb["title"], rb["use_when"]


class _Fts5Index:
    engine = "sqlite-fts5"

    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.RLock()
        self.db.execute("CREATE VIRTUAL TABLE docs USING fts5(doc_id UNINDEXED, kind UNINDEXED, "
                        "title, body, tokenize='unicode61')")

    def upsert(self, doc_id, kind, title, body):
        with self.lock:
            self.db.execute("DELETE FROM docs WHERE doc_id = ?", (doc_id,))
            self.db.execute("INSERT INTO docs (doc_id, kind, title, body) VALUES (?, ?, ?, ?)",
                            (doc_id, kind, " ".join(index_terms(title)), " ".join(index_terms(body))))

    def search(self, terms, limit=50):
        if not terms:
            return []
        query = " OR ".join('"%s"' % t.replace('"', "") for t in terms)
        with self.lock:
            rows = self.db.execute(
                "SELECT doc_id, kind, bm25(docs, 0.0, 0.0, ?, ?) AS rank FROM docs WHERE docs MATCH ? "
                "ORDER BY rank LIMIT ?", (TITLE_WEIGHT, BODY_WEIGHT, query, limit)).fetchall()
        return [(doc_id, kind, -rank) for doc_id, kind, rank in rows]


class _PythonBm25Index:
    """Same scoring as FTS5's bm25(): per-column weighted term frequency, document length
    summed over columns, IDF clamped to a small positive value."""
    engine = "python-bm25"

    def __init__(self):
        self.docs = {}  # doc_id -> (kind, {term: weighted freq}, length, set(terms))

    def upsert(self, doc_id, kind, title, body):
        t, b = index_terms(title), index_terms(body)
        freq = {}
        for term in t:
            freq[term] = freq.get(term, 0.0) + TITLE_WEIGHT
        for term in b:
            freq[term] = freq.get(term, 0.0) + BODY_WEIGHT
        self.docs[doc_id] = (kind, freq, len(t) + len(b), set(t) | set(b))

    def search(self, terms, limit=50):
        if not terms or not self.docs:
            return []
        n = len(self.docs)
        avgdl = sum(d[2] for d in self.docs.values()) / n
        idf = {}
        for term in set(terms):
            df = sum(1 for d in self.docs.values() if term in d[3])
            value = math.log((n - df + 0.5) / (df + 0.5))
            idf[term] = value if value > 0 else 1e-6
        results = []
        for doc_id, (kind, freq, length, present) in self.docs.items():
            if not present.intersection(terms):
                continue
            score = 0.0
            for term in terms:
                f = freq.get(term, 0.0)
                if f:
                    score += idf[term] * (f * (K1 + 1)) / (f + K1 * (1 - B + B * length / avgdl))
            results.append((doc_id, kind, score))
        results.sort(key=lambda r: (-r[2], r[0]))
        return results[:limit]


def make_index(prefer_fts5=True):
    if prefer_fts5 and fts5_available():
        return _Fts5Index()
    return _PythonBm25Index()
