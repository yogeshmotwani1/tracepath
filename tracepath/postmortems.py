"""Search over real, public post-mortems (a second knowledge source).

For the incident under discussion Tracepath shows the most similar public post-mortems,
so on-call engineers can see how other companies handled the same failure. When a
question matches no internal incident, the post-mortems are searched directly.
Ranking is keyword (BM25), or hybrid with embeddings via reciprocal rank fusion.
"""
from .index import make_index
from .text import content_terms, expand

RRF_K = 60


class PostmortemIndex:
    def __init__(self, data, prefer_fts5=True, vectors=None):
        self.source = data.get("source")
        self.entries = {e["id"]: e for e in data["postmortems"]}
        self.index = make_index(prefer_fts5)
        for e in self.entries.values():
            self.index.upsert(e["id"], "postmortem", f"{e['company']} {e['section']}", e["summary"])
        self.vectors = vectors  # VectorIndex of post-mortem embeddings, or None
        self._similar = {}

    @property
    def mode(self):
        return "hybrid" if self.vectors is not None else "keyword"

    def search(self, terms, limit=3, query_vector=None, mode=None):
        mode = mode or (self.mode if query_vector is not None else "keyword")
        lexical = [(d, s) for d, _, s in self.index.search(expand(terms), limit=len(self.entries))]
        if mode == "keyword" or self.vectors is None or query_vector is None:
            ranked = lexical
        else:
            vector = self.vectors.search(query_vector, list(self.entries))
            if mode == "vector":
                ranked = vector
            else:
                lex_rank = {d: k + 1 for k, (d, _) in enumerate(lexical)}
                ranked = []
                for k, (d, _) in enumerate(vector):
                    score = 1 / (RRF_K + k + 1) + (1 / (RRF_K + lex_rank[d]) if d in lex_rank else 0.0)
                    ranked.append((d, score))
                ranked.sort(key=lambda r: (-r[1], r[0]))
        out = []
        for doc_id, score in ranked[:limit]:
            e = self.entries[doc_id]
            out.append({"id": doc_id, "score": round(score, 5), "company": e["company"],
                        "section": e["section"], "summary": e["summary"], "url": e["url"]})
        return out

    def similar_to_incident(self, incident, incident_vector=None, limit=3):
        """Public post-mortems most like an internal incident (cached per incident)."""
        key = (incident["id"], limit, incident_vector is not None)
        if key not in self._similar:
            text = f"{incident['title']} {incident['symptoms']} {incident['error']}"
            self._similar[key] = self.search(content_terms(text), limit=limit, query_vector=incident_vector)
        return self._similar[key]


def evaluate_postmortems(index, questions, mode="keyword", queries=None):
    rows = []
    for q in questions:
        qv = (queries or {}).get(q["question"]) if mode != "keyword" else None
        ranked = index.search(content_terms(q["question"]), limit=len(index.entries), query_vector=qv, mode=mode)
        ids = [r["id"] for r in ranked]
        rank = ids.index(q["postmortem"]) + 1 if q["postmortem"] in ids else None
        rows.append({"id": q["id"], "question": q["question"], "gold": q["postmortem"],
                     "top": ids[0] if ids else None, "rank": rank})
    n = len(rows)
    return {"mode": mode, "questions": n,
            "top1": sum(1 for r in rows if r["rank"] == 1),
            "top3": sum(1 for r in rows if r["rank"] and r["rank"] <= 3),
            "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3)}, rows
