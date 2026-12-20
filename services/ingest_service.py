"""Runbook ingestion service.

Owns runbook edits. Each change gets the next version number, is stored in SQLite, and is
published to the runbook-updates stream (Redis Streams, or the file log locally) keyed by runbook id.

    GET  /health
    GET  /runbooks
    GET  /runbooks/<id>
    PUT  /runbooks/<id>   {"title"?, "use_when"?, "steps"?}  -> new version + event offset

Run:  python -m services.ingest_service        (port 8001)
"""
import os

from flask import Flask, jsonify, request

from tracepath import load_json
from tracepath.events import TOPIC, RunbookEvent, make_bus
from tracepath.store import RunbookStore


def create_app(bus=None, db_path=None, graph=None):
    app = Flask("tracepath-ingest")
    store = RunbookStore(db_path or os.environ.get("TRACEPATH_INGEST_DB", "var/ingest.db"),
                         graph or load_json("graph.json"))
    bus = bus or make_bus()
    app.config.update(store=store, bus=bus)

    @app.get("/health")
    def health():
        return jsonify(status="ok", runbooks=len(store.all()), bus=type(bus).__name__)

    @app.get("/runbooks")
    def list_runbooks():
        return jsonify(store.all())

    @app.get("/runbooks/<rid>")
    def get_runbook(rid):
        rb = store.get(rid)
        return (jsonify(rb), 200) if rb else (jsonify(error="not found"), 404)

    @app.put("/runbooks/<rid>")
    def update_runbook(rid):
        body = request.get_json(silent=True) or {}
        steps = body.get("steps")
        if steps is not None and (not isinstance(steps, list) or not all(isinstance(s, str) and s.strip() for s in steps)):
            return jsonify(error="steps must be a list of non-empty strings"), 400
        rb = store.update(rid, body)
        if rb is None:
            return jsonify(error="not found"), 404
        event = RunbookEvent(rb["id"], rb["version"], rb["title"], rb["use_when"], rb["steps"])
        offset = bus.publish(TOPIC, rb["id"], event.to_dict())
        return jsonify(runbook=rb, event_id=event.event_id, offset=offset)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 8001)), threaded=True)
