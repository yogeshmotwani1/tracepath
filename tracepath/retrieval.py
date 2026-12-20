"""Graph-aware retrieval (GraphRAG).

1. BM25 search over incident and runbook documents.
2. Score propagation over the graph: an incident whose runbook also matches the question
   gets a boost, and an incident on a service the question names gets a boost.
3. The best incident is then expanded along graph edges into its change, the team to
   page and the runbook, which become the evidence for the answer.
"""
from .index import incident_document, make_index, runbook_document
from .text import expand, index_terms, tokens

RUNBOOK_BOOST = 0.35     # share of a matching runbook's score added to its incidents
SERVICE_BOOST = 1.5      # added when the question names the incident's service
RRF_K = 60               # reciprocal rank fusion constant (the standard value, not tuned)

# Plain-language names people use for services.
SERVICE_ALIASES = {
    "checkout": {"checkout"},
    "cart": {"cart", "basket"},
    "payments-gateway": {"gateway", "acquirer", "card"},
    "ledger": {"ledger", "settlement", "finance"},
    "auth": {"auth", "login", "signin", "mfa"},
    "sessions": {"session", "sessions", "redis"},
    "email-notifications": {"email", "emails", "mail", "mails"},
    "sms-notifications": {"sms", "text", "texts"},
    "search": {"search", "searchable", "typeahead", "autocomplete", "indexer"},
    "recommendations": {"recs", "recommendation", "recommendations", "suggestions"},
    "inventory": {"inventory", "stock", "reservation", "reservations", "warehouse"},
    "shipping": {"shipping", "label", "labels", "carrier", "tracking", "returns"},
    "cdn-media": {"cdn", "image", "images", "pictures", "photos", "origin"},
    "api-gateway": {"api", "partner", "partners", "edge"},
    "mobile-api": {"android", "ios", "iphone", "app", "mobile"},
}


class GraphRetriever:
    def __init__(self, graph, prefer_fts5=True, vectors=None, embedder=None):
        self.graph = graph
        self.index = make_index(prefer_fts5)
        self.vectors = vectors      # VectorIndex of incident embeddings, or None
        self.embedder = embedder    # embeds questions server-side; the browser passes vectors in
        self.version = 0
        self._terms = {}  # doc id -> set of indexed terms, used for coverage checks
        for inc in graph.nodes("incident"):
            self._index_incident(inc)
        for rb in graph.nodes("runbook"):
            self._index_runbook(rb)

    @property
    def engine(self):
        return self.index.engine

    @property
    def mode(self):
        return "hybrid" if self.vectors is not None else "keyword"

    def _index_incident(self, inc):
        change = self.graph.node(inc["change"])
        service = self.graph.node(inc["service"])
        title, body = incident_document(inc, change, service)
        self.index.upsert(inc["id"], "incident", title, body)
        self._terms[inc["id"]] = set(index_terms(title + " " + body))

    def _index_runbook(self, rb):
        title, body = runbook_document(rb)
        self.index.upsert(rb["id"], "runbook", title, body)
        self._terms[rb["id"]] = set(index_terms(title + " " + body))

    def reindex_runbook(self, rb):
        self._index_runbook(rb)
        self.version += 1

    def coverage(self, incident_id, question_terms):
        """How many of the question's own terms (with their synonyms) the incident or its
        runbook contains. Off-topic questions usually share at most one word."""
        inc = self.graph.node(incident_id)
        known = self._terms.get(incident_id, set()) | self._terms.get(inc["runbook"], set())
        return sum(1 for t in dict.fromkeys(question_terms) if set(expand([t])) & known)

    def search(self, question_terms, limit=5, question=None, query_vector=None, mode=None):
        """Rank incidents. mode: 'keyword' (BM25 + graph signals), 'vector' (embeddings only)
        or 'hybrid' (reciprocal rank fusion of the two). Defaults to hybrid when incident
        embeddings and a question vector (or an embedder) are available."""
        mode = mode or self.mode
        lexical = self._keyword(question_terms)
        if mode == "keyword" or self.vectors is None:
            return lexical if limit is None else lexical[:limit]
        if query_vector is None:
            if self.embedder is None or question is None:
                return lexical if limit is None else lexical[:limit]
            query_vector = self.embedder.embed([question])[0]
        ids = [i["id"] for i in self.graph.nodes("incident")]
        vector = self.vectors.search(query_vector, ids)
        cosine = dict(vector)
        lex_rank = {r["id"]: k + 1 for k, r in enumerate(lexical)}
        vec_rank = {d: k + 1 for k, (d, _) in enumerate(vector)}
        lex_by_id = {r["id"]: r for r in lexical}
        runbook = {i["id"]: i["runbook"] for i in self.graph.nodes("incident")}
        fused = []
        for doc_id in ids:
            if mode == "vector":
                score = cosine.get(doc_id, 0.0)
            else:
                score = 1 / (RRF_K + vec_rank[doc_id])
                if doc_id in lex_rank:
                    score += 1 / (RRF_K + lex_rank[doc_id])
            lex = lex_by_id.get(doc_id, {})
            fused.append({"id": doc_id, "score": round(score, 6), "runbook": runbook[doc_id],
                          "lex_score": lex.get("score", 0.0), "text_score": lex.get("text_score", 0.0),
                          "cosine": round(cosine.get(doc_id, 0.0), 4),
                          "lex_rank": lex_rank.get(doc_id), "vec_rank": vec_rank[doc_id]})
        fused.sort(key=lambda r: (-r["score"], r["id"]))
        return fused if limit is None else fused[:limit]

    def _keyword(self, question_terms):
        """BM25 over incidents and runbooks, plus graph signals."""
        terms = expand(question_terms)
        hits = self.index.search(terms, limit=80)
        inc_scores = {d: s for d, k, s in hits if k == "incident"}
        rb_scores = {d: s for d, k, s in hits if k == "runbook"}

        raw = set()
        for t in question_terms:
            raw.update(tokens(t))
        named_services = {svc for svc, names in SERVICE_ALIASES.items() if raw & names}

        ranked = []
        for inc in self.graph.nodes("incident"):
            base = inc_scores.get(inc["id"], 0.0)
            boost = RUNBOOK_BOOST * rb_scores.get(inc["runbook"], 0.0)
            if inc["service"] in named_services:
                boost += SERVICE_BOOST
            score = base + boost if base > 0 else 0.0
            if score > 0:
                ranked.append({"id": inc["id"], "score": round(score, 4), "runbook": inc["runbook"],
                               "text_score": round(base, 4), "lex_score": round(score, 4)})
        ranked.sort(key=lambda r: (-r["score"], r["id"]))
        return ranked
