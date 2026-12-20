"""The conversational assistant: keeps per-thread focus so follow-up questions such as
"what caused it?" or "who should we page?" stay on the incident under discussion, and
switches only when a new question clearly matches a different incident."""
import threading
import uuid

from .answer import ExtractiveAnswerer
from .cache import SingleFlightCache
from .graph import KnowledgeGraph
from .retrieval import GraphRetriever
from .text import content_terms, detect_intent, tokens

MIN_SCORE = 4.0       # below this, no incident is considered a match
SWITCH_RATIO = 1.3    # a different incident must beat the current one by this factor
FOCUS_FLOOR = 4.0     # minimum score credited to the current incident when comparing
MIN_COVERAGE = 2      # question terms that must match (fewer if the question is that short)


class Assistant:
    def __init__(self, graph_data, answerer=None, cache=None, prefer_fts5=True, vectors=None, embedder=None,
                 postmortems=None):
        self.graph = KnowledgeGraph(graph_data)
        self.retriever = GraphRetriever(self.graph, prefer_fts5=prefer_fts5, vectors=vectors, embedder=embedder)
        self.answerer = answerer or ExtractiveAnswerer()
        self.cache = cache or SingleFlightCache()
        self.postmortems = postmortems  # PostmortemIndex of real public post-mortems, or None
        self.threads = {}
        self._lock = threading.Lock()

    def _thread(self, thread_id):
        with self._lock:
            return self.threads.setdefault(thread_id, {"focus": None, "turns": 0})

    def _passes(self, cand, terms):
        """Enough word-level evidence that the question is about this incident."""
        return cand["lex_score"] >= MIN_SCORE and \
            self.retriever.coverage(cand["id"], terms) >= min(MIN_COVERAGE, len(set(terms)))

    def ask(self, question, thread_id=None, query_vector=None):
        thread_id = thread_id or uuid.uuid4().hex[:12]
        thread = self._thread(thread_id)
        intent = detect_intent(question)
        terms = content_terms(question)
        ranked = self.retriever.search(terms, limit=None, question=question,
                                       query_vector=query_vector) if terms else []
        focus, switched = thread["focus"], False

        # Best-ranked of the top three that the question's own words support.
        top = next((c for c in ranked[:3] if self._passes(c, terms)), None)
        if top:
            if focus is None:
                focus = top["id"]
            elif top["id"] != focus:
                current = next((r["lex_score"] for r in ranked if r["id"] == focus), 0.0)
                if top["lex_score"] >= SWITCH_RATIO * max(current, FOCUS_FLOOR):
                    focus, switched = top["id"], True

        thread["turns"] += 1
        result = {"thread_id": thread_id, "question": question, "intent": intent,
                  "candidates": [{"id": r["id"], "score": r["score"], "lex_score": r["lex_score"],
                                  "cosine": r.get("cosine")} for r in ranked[:3]],
                  "engine": self.retriever.engine, "retrieval": self.retriever.mode
                  if query_vector is not None or self.retriever.embedder else "keyword",
                  "answerer": self.answerer.name}
        if focus is None:
            similar = []
            if self.postmortems and terms:
                if query_vector is None and self.retriever.embedder is not None:
                    query_vector = self.retriever.embedder.embed([question])[0]
                similar = self.postmortems.search(terms, limit=3, query_vector=query_vector)
            result.update(incident=None, switched=False, evidence_path=[], cache="none",
                          similar_postmortems=similar,
                          answer="I couldn't match that to a known incident. Describe the symptom "
                                 "or paste the error message." +
                                 (" The closest public post-mortems are listed." if similar else ""))
            return result

        thread["focus"] = focus
        ev = self.graph.evidence(focus)
        key = (" ".join(tokens(question)), intent, focus, self.retriever.version)
        answer, how = self.cache.get_or_compute(
            key, lambda: self.answerer.answer(question, intent, ev))
        result.update(incident=focus, switched=switched, evidence_path=ev["path"], cache=how,
                      answer=answer, runbook_version=ev["runbook"].get("version", 1))
        if self.postmortems:
            vecs = self.retriever.vectors
            inc_vec = vecs.vectors.get(focus) if vecs is not None else None
            result["similar_postmortems"] = self.postmortems.similar_to_incident(ev["incident"], inc_vec)
        return result

    def reset(self, thread_id):
        with self._lock:
            self.threads.pop(thread_id, None)
