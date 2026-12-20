"""The Redis Streams transport against a real redis-server (skipped if it is not installed)."""
import shutil
import socket
import subprocess
import time

import pytest

from services.ingest_service import create_app as ingest_app
from services.search_service import create_app as search_app
from tracepath import Assistant
from tracepath.events import TOPIC, RedisStreamBus, RunbookEvent, RunbookIndexer
from tracepath.redis_client import RedisClient, RedisError

pytestmark = pytest.mark.skipif(shutil.which("redis-server") is None, reason="redis-server not installed")
Q = "people hitting pay are stuck on a spinner for half a minute and then it errors"


@pytest.fixture
def redis_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"redis://127.0.0.1:{port}/0"
    for _ in range(50):
        try:
            if RedisClient(url).execute("PING") == "PONG":
                break
        except OSError:
            time.sleep(0.05)
    yield url
    proc.terminate()
    proc.wait(5)


def event(version, step):
    return RunbookEvent("RB-01", version, "Bound retry time", "Timeouts.", [step, "Watch p99."])


def fix_answer(assistant, thread="t"):
    assistant.ask(Q, thread)
    return assistant.ask("How do we recover?", thread)


def test_client_round_trips_and_errors(redis_url):
    c = RedisClient(redis_url)
    assert c.execute("SET", "k", "välue") == "OK" and c.execute("GET", "k") == "välue"
    assert c.execute("INCR", "n") == 1 and c.execute("GET", "missing") is None
    with pytest.raises(RedisError):
        c.execute("NOT_A_COMMAND")


def test_consumer_group_applies_acks_and_ignores_stale(redis_url, graph):
    bus = RedisStreamBus(redis_url)
    a = Assistant(graph)
    idx = RunbookIndexer(a, bus)
    for v, step in [(3, "Version three step."), (2, "Late version two."), (3, "Duplicate three.")]:
        bus.publish(TOPIC, "RB-01", event(v, step).to_dict())
    assert idx.poll_once() == 3
    assert idx.stats["applied"] == 1 and idx.stats["stale_ignored"] == 2
    assert "Version three step." in fix_answer(a)["answer"]
    pending = RedisClient(redis_url).execute("XPENDING", TOPIC, "search-service")
    assert pending[0] == 0  # everything acknowledged


def test_restart_replays_the_stream(redis_url, graph):
    bus = RedisStreamBus(redis_url)
    bus.publish(TOPIC, "RB-01", event(2, "Restore the 500 ms deadline.").to_dict())
    bus.publish(TOPIC, "RB-01", event(3, "Restore the 650 ms deadline.").to_dict())
    RunbookIndexer(Assistant(graph), bus).poll_once()   # first process consumes and acks
    restarted = Assistant(graph)
    idx = RunbookIndexer(restarted, bus)
    assert idx.poll_once() == 0                          # nothing new for the group
    assert idx.replay() == 2                             # but a restart rebuilds from the stream
    res = fix_answer(restarted)
    assert "650 ms" in res["answer"] and res["runbook_version"] == 3


def test_services_over_redis(redis_url, graph, tmp_path):
    bus = RedisStreamBus(redis_url)
    ingest = ingest_app(bus=bus, db_path=str(tmp_path / "ingest.db"), graph=graph).test_client()
    search = search_app(bus=bus, graph=graph, background=False, hybrid=False)
    r = ingest.put("/runbooks/RB-01", json={"steps": ["Through Redis Streams.", "Watch p99."]})
    assert r.status_code == 200 and "-" in str(r.get_json()["offset"])  # a stream entry id
    search.config["indexer"].poll_once()
    c = search.test_client()
    c.post("/ask", json={"question": Q, "thread_id": "r"})
    assert "Through Redis Streams." in c.post("/ask", json={"question": "How do we recover?", "thread_id": "r"}).get_json()["answer"]
    restarted = search_app(bus=bus, graph=graph, background=False, hybrid=False)
    assert restarted.config["replayed_on_start"] == 1
