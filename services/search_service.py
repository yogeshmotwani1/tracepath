"""Search and answer service.

Holds the knowledge graph and FTS5 index in memory. On startup it replays the
runbook-updates topic from the beginning to rebuild its index, then keeps polling for new
events in a background thread. Stale or duplicate events (version not newer than the
indexed one) are ignored.

    GET  /health
    POST /ask              {"question": "...", "thread_id"?: "..."}
    GET  /incidents/<id>   evidence for one incident
    POST /admin/replay     replay the topic from the beginning

Run:  python -m services.search_service        (port 8002)
"""
import os
import threading
import time

from flask import Flask, jsonify, request

from tracepath import Assistant, load_json
from tracepath.answer import make_answerer
from tracepath.embeddings import make_embedder
from tracepath.evaluate import load_embeddings, load_postmortems
from tracepath.events import RunbookIndexer, make_bus


def _hybrid_parts():
    """Incident and post-mortem embeddings plus a question embedder; Nones to stay keyword-only."""
    vectors, _, pm_vectors = load_embeddings(with_postmortems=True)
    if vectors is None:
        return None, None, None
    try:
        embedder = make_embedder()
    except Exception:  # onnxruntime or model files missing
        return None, None, None
    return (vectors, embedder, pm_vectors) if embedder else (None, None, None)


def create_app(bus=None, graph=None, answerer=None, background=True, poll_interval=0.5, hybrid=True):
    app = Flask("tracepath-search")
    vectors, embedder, pm_vectors = _hybrid_parts() if hybrid else (None, None, None)
    assistant = Assistant(graph or load_json("graph.json"), answerer=answerer or make_answerer(),
                          vectors=vectors, embedder=embedder,
                          postmortems=load_postmortems(pm_vectors=pm_vectors))
    indexer = RunbookIndexer(assistant, bus or make_bus())
    replayed = indexer.replay()
    app.config.update(assistant=assistant, indexer=indexer, replayed_on_start=replayed)

    if background:
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                try:
                    if indexer.poll_once() == 0:
                        stop.wait(poll_interval)
                except Exception:  # keep serving answers if the log is briefly unavailable
                    stop.wait(poll_interval * 4)

        threading.Thread(target=loop, name="runbook-consumer", daemon=True).start()
        app.config["stop"] = stop

    @app.get("/health")
    def health():
        return jsonify(status="ok", engine=assistant.retriever.engine, retrieval=assistant.retriever.mode,
                       answerer=assistant.answerer.name,
                       index_version=assistant.retriever.version, replayed_on_start=replayed,
                       consumer=indexer.stats, cache=assistant.cache.stats)

    @app.post("/ask")
    def ask():
        body = request.get_json(silent=True) or {}
        question = (body.get("question") or "").strip()
        if not question:
            return jsonify(error="question is required"), 400
        started = time.perf_counter()
        result = assistant.ask(question, thread_id=body.get("thread_id"))
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return jsonify(result)

    @app.get("/incidents/<iid>")
    def incident(iid):
        if not assistant.graph.node(iid):
            return jsonify(error="not found"), 404
        return jsonify(assistant.graph.evidence(iid))

    @app.post("/admin/replay")
    def replay():
        return jsonify(replayed=indexer.replay(), consumer=indexer.stats)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 8002)), threaded=True)
