"""The two microservices talking through the event log, via their REST APIs."""
from services.ingest_service import create_app as ingest_app
from services.search_service import create_app as search_app
from tracepath.events import TOPIC, FileLogBus, RunbookEvent

Q = "people hitting pay are stuck on a spinner for half a minute and then it errors"


def make(tmp_path, graph):
    bus = FileLogBus(str(tmp_path / "events"))
    ingest = ingest_app(bus=bus, db_path=str(tmp_path / "ingest.db"), graph=graph).test_client()
    search_flask = search_app(bus=bus, graph=graph, background=False)
    return bus, ingest, search_flask


def ask(client, q, thread="t"):
    return client.post("/ask", json={"question": q, "thread_id": thread}).get_json()


def test_ask_endpoint(tmp_path, graph):
    _, _, search = make(tmp_path, graph)
    c = search.test_client()
    res = ask(c, Q)
    assert res["incident"] == "INC-01" and res["latency_ms"] >= 0
    assert c.post("/ask", json={}).status_code == 400
    assert c.get("/health").get_json()["engine"] == "sqlite-fts5"
    assert c.get("/incidents/INC-01").get_json()["runbook"]["id"] == "RB-01"
    assert c.get("/incidents/NOPE").status_code == 404


def test_runbook_update_flows_from_ingest_to_search(tmp_path, graph):
    bus, ingest, search = make(tmp_path, graph)
    c = search.test_client()
    r = ingest.put("/runbooks/RB-01", json={"steps": ["Restore the 500 ms deadline.", "Watch p99."]})
    assert r.status_code == 200 and r.get_json()["runbook"]["version"] == 2
    search.config["indexer"].poll_once()
    ask(c, Q)
    res = ask(c, "How do we recover?")
    assert "500 ms" in res["answer"] and res["runbook_version"] == 2


def test_stale_event_is_ignored_by_search(tmp_path, graph):
    bus, ingest, search = make(tmp_path, graph)
    ingest.put("/runbooks/RB-01", json={"steps": ["v2 step."]})
    ingest.put("/runbooks/RB-01", json={"steps": ["v3 step."]})
    old = RunbookEvent("RB-01", 2, "Old", "Old", ["stale step."])
    bus.publish(TOPIC, "RB-01", old.to_dict())  # a late, out-of-order delivery
    search.config["indexer"].poll_once()
    c = search.test_client()
    ask(c, Q)
    assert "v3 step." in ask(c, "How do we recover?")["answer"]
    assert c.get("/health").get_json()["consumer"]["stale_ignored"] == 1


def test_search_service_restart_replays_log(tmp_path, graph):
    bus, ingest, _ = make(tmp_path, graph)
    ingest.put("/runbooks/RB-01", json={"steps": ["Survives a restart."]})
    restarted = search_app(bus=bus, graph=graph, background=False)
    assert restarted.config["replayed_on_start"] == 1
    c = restarted.test_client()
    ask(c, Q)
    assert "Survives a restart." in ask(c, "How do we recover?")["answer"]


def test_ingest_validation(tmp_path, graph):
    _, ingest, _ = make(tmp_path, graph)
    assert ingest.put("/runbooks/RB-99", json={"steps": ["x"]}).status_code == 404
    assert ingest.put("/runbooks/RB-01", json={"steps": "not a list"}).status_code == 400
    assert ingest.get("/runbooks/RB-01").get_json()["version"] == 1
