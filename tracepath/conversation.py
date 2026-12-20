"""The conversational assistant: keeps per-thread focus so follow-up questions such as
"what caused it?" or "who should we page?" stay on the incident under discussion, and
switches only when a new question clearly matches a different incident. Small talk gets a
short reply, and a message that matches neither the current incident nor any other is
answered as unmatched instead of repeating the current incident."""
import threading
import uuid

from .answer import ExtractiveAnswerer
from .cache import SingleFlightCache
from .graph import KnowledgeGraph
from .retrieval import GraphRetriever
from .text import FOLLOW_UP_WORDS, answer_style, content_terms, detect_intent, small_talk, tokens

MIN_SCORE = 4.0       # below this, no incident is considered a match
SWITCH_RATIO = 1.3    # a different incident must beat the current one by this factor
FOCUS_FLOOR = 4.0     # minimum score credited to the current incident when comparing
MIN_COVERAGE = 2      # question terms that must match (fewer if the question is that short)

INTRO = ("Describe what broke (a symptom, an error message or a service) and I'll find the matching "
         "incident, the change behind it, the team to page and the runbook.")
EXAMPLE = 'For example: "checkout is timing out after a deploy".'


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
            return self.threads.setdefault(thread_id, {"focus": None, "turns": 0, "last_intent": None})

    def _passes(self, cand, terms):
        """Enough word-level evidence that the question is about this incident."""
        return cand["lex_score"] >= MIN_SCORE and \
            self.retriever.coverage(cand["id"], terms) >= min(MIN_COVERAGE, len(set(terms)))

    def _focus_hint(self, focus):
        title = self.graph.node(focus)["title"]
        return f"We're on {focus}, {title}: ask what caused it, who to page or how to recover."

    def _chat_reply(self, kind, focus):
        hint = self._focus_hint(focus) if focus else None
        if kind == "greeting":
            return " ".join(["Hi!", INTRO, hint or EXAMPLE])
        if kind == "help":
            return " ".join([INTRO, hint or EXAMPLE])
        if kind == "thanks":
            return " ".join(["Glad to help.", hint or "Describe another problem whenever you're ready."])
        return hint or " ".join([INTRO, EXAMPLE])

    def ask(self, question, thread_id=None, query_vector=None):
        thread_id = thread_id or uuid.uuid4().hex[:12]
        thread = self._thread(thread_id)
        chat = small_talk(question)
        if chat:
            thread["turns"] += 1
            return {"thread_id": thread_id, "question": question, "intent": "chat", "kind": chat,
                    "candidates": [], "engine": self.retriever.engine, "retrieval": "none",
                    "answerer": "none", "incident": None, "switched": False, "evidence_path": [],
                    "cache": "none", "similar_postmortems": [], "focus": thread["focus"],
                    "answer": self._chat_reply(chat, thread["focus"])}
        intent = detect_intent(question)
        style = answer_style(question)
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
        elif focus is not None and terms and not set(tokens(question)) & FOLLOW_UP_WORDS \
                and self.retriever.coverage(focus, terms) == 0:
            # Words about something else, matching neither this incident nor any other.
            focus = None

        thread["turns"] += 1
        result = {"thread_id": thread_id, "question": question, "intent": intent,
                  "candidates": [{"id": r["id"], "score": r["score"], "lex_score": r["lex_score"],
                                  "cosine": r.get("cosine")} for r in ranked[:3]],
                  "engine": self.retriever.engine, "retrieval": self.retriever.mode
                  if query_vector is not None or self.retriever.embedder else "keyword",
                  "answerer": self.answerer.name}
        if focus is None:
            kept = thread["focus"]
            similar = []
            if self.postmortems and terms:
                if query_vector is None and self.retriever.embedder is not None:
                    query_vector = self.retriever.embedder.embed([question])[0]
                similar = self.postmortems.search(terms, limit=3, query_vector=query_vector)
            result.update(incident=None, switched=False, evidence_path=[], cache="none",
                          similar_postmortems=similar, focus=kept,
                          answer="I couldn't match that to a known incident. Describe the symptom "
                                 "or paste the error message." +
                                 (" The closest public post-mortems are listed." if similar else "") +
                                 (f" Still on {kept} if you have a follow-up." if kept else ""))
            return result

        # "Explain each in detail" or "list them" with no topic of its own is about whatever
        # the previous answer in this thread covered.
        if (style["detail"] or style["bullets"]) and intent == "overview" and not switched \
                and focus == thread["focus"] and thread["last_intent"]:
            intent = thread["last_intent"]
        thread["focus"], thread["last_intent"] = focus, intent
        ev = self.graph.evidence(focus)
        key = (" ".join(tokens(question)), intent, style["detail"], style["bullets"], focus,
               self.retriever.version)
        styled = style if (style["detail"] or style["bullets"]) else {}
        answer, how = self.cache.get_or_compute(
            key, lambda: self.answerer.answer(question, intent, ev, **styled))
        result.update(incident=focus, switched=switched, evidence_path=ev["path"], cache=how,
                      answer=answer, intent=intent, detail=style["detail"], bullets=style["bullets"],
                      runbook_version=ev["runbook"].get("version", 1))
        if self.postmortems:
            vecs = self.retriever.vectors
            inc_vec = vecs.vectors.get(focus) if vecs is not None else None
            result["similar_postmortems"] = self.postmortems.similar_to_incident(ev["incident"], inc_vec)
        return result

    def reset(self, thread_id):
        with self._lock:
            self.threads.pop(thread_id, None)
