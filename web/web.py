"""Browser entry point. The website loads the tracepath package into Pyodide and drives it
through this module: the same Assistant, RunbookStore, event log and RunbookIndexer the
services use. A browser cannot run Redis, so the file-backed log (same offsets, commits and
replay) stands in for Redis Streams. The page computes question embeddings with
transformers.js and shows the prompt the service would send to its open-source LLM."""
import json
import shutil

from tracepath.answer import build_messages

from tracepath import evaluate, load_json
from tracepath.evaluate import load_embeddings, load_postmortems
from tracepath.conversation import Assistant
from tracepath.events import TOPIC, FileLogBus, RunbookEvent, RunbookIndexer
from tracepath.store import RunbookStore

LOG_DIR = "/tmp/tracepath-log"


class Web:
    def __init__(self):
        self.graph = load_json("graph.json")
        self.vectors, self.queries, pm_vectors = load_embeddings(with_postmortems=True)
        self.postmortems = load_postmortems(pm_vectors=pm_vectors)
        shutil.rmtree(LOG_DIR, ignore_errors=True)
        self.bus = FileLogBus(LOG_DIR)
        self.store = RunbookStore(":memory:", self.graph)  # the ingestion service's database
        self.restarts = 0
        self._start_search()

    def _start_search(self):
        """What the search service does on boot: fresh graph and index, then replay the log."""
        self.assistant = Assistant(self.graph, vectors=self.vectors, postmortems=self.postmortems)
        self.indexer = RunbookIndexer(self.assistant, self.bus)
        return self.indexer.replay()

    # chat -----------------------------------------------------------------------------
    def ask(self, question, thread_id, vector_json=None):
        """vector_json: the question's embedding from transformers.js, or None for keyword-only."""
        vec = json.loads(vector_json) if vector_json else self.queries.get(question)
        return json.dumps(self.assistant.ask(question, thread_id, query_vector=vec))

    def llm_messages(self, question, incident_id, intent):
        """The exact chat messages the service would send to the open-source LLM."""
        ev = self.assistant.graph.evidence(incident_id)
        return json.dumps(build_messages(question, intent, ev))

    def has_vector(self, question):
        """True if this question's embedding was precomputed (no model needed)."""
        return question in self.queries

    # event log demo -------------------------------------------------------------------
    def runbook(self, rid):
        return json.dumps(self.store.get(rid))

    def edit_runbook(self, rid, steps_json):
        rb = self.store.update(rid, {"steps": json.loads(steps_json)})
        ev = RunbookEvent(rb["id"], rb["version"], rb["title"], rb["use_when"], rb["steps"])
        offset = self.bus.publish(TOPIC, rid, ev.to_dict())
        return json.dumps({"version": rb["version"], "offset": offset})

    def send_stale(self, rid):
        """Simulate a late, out-of-order delivery of an older version."""
        rb = self.store.get(rid)
        old = max(1, rb["version"] - 1)
        ev = RunbookEvent(rid, old, rb["title"], rb["use_when"], ["(stale copy) " + s for s in rb["steps"]])
        offset = self.bus.publish(TOPIC, rid, ev.to_dict())
        return json.dumps({"version": old, "offset": offset})

    def poll(self):
        n = self.indexer.poll_once()
        return json.dumps({"consumed": n})

    def restart(self):
        self.restarts += 1
        replayed = self._start_search()
        return json.dumps({"replayed": replayed})

    def status(self, rid):
        node = self.assistant.graph.node(rid)
        log = [{"offset": r.offset, "key": r.key, "version": r.value["version"],
                "first_step": r.value["steps"][0]} for r in self.bus.read(TOPIC, 0, 10_000)]
        return json.dumps({
            "store_version": self.store.get(rid)["version"],
            "indexed_version": node.get("version", 1), "indexed_steps": node["steps"],
            "committed": self.indexer.consumer.committed(), "position": self.indexer.consumer.position,
            "stats": self.indexer.stats, "restarts": self.restarts, "log": log,
            "engine": self.assistant.retriever.engine,
        })

    # evaluation -----------------------------------------------------------------------
    def run_eval(self):
        result = evaluate.run(prefer_fts5=True)
        keep = ("engine", "embedding_model", "modes", "retrieval", "conversation", "conversation_by_mode",
                "questions", "questions_keyword", "postmortems")
        return json.dumps({k: result[k] for k in keep})


web = Web()
