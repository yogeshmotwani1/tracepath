import threading
import time

import pytest

from tracepath import Assistant
from tracepath.cache import SingleFlightCache


def test_sixteen_concurrent_identical_requests_make_one_call():
    cache = SingleFlightCache()
    calls = []
    start = threading.Barrier(16)

    def slow_llm():
        calls.append(1)
        time.sleep(0.2)
        return "answer"

    results = []

    def worker():
        start.wait()
        results.append(cache.get_or_compute("same question", slow_llm))

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(calls) == 1
    assert [v for v, _ in results] == ["answer"] * 16
    hows = sorted(h for _, h in results)
    assert hows.count("computed") == 1 and hows.count("coalesced") == 15
    assert cache.get_or_compute("same question", slow_llm) == ("answer", "hit")


def test_different_questions_are_not_merged():
    cache = SingleFlightCache()
    assert cache.get_or_compute("a", lambda: 1)[0] == 1
    assert cache.get_or_compute("b", lambda: 2)[0] == 2
    assert cache.stats["computed"] == 2


def test_errors_reach_waiters_and_are_not_cached():
    cache = SingleFlightCache()
    gate = threading.Event()
    errors = []

    def failing():
        gate.wait(1)
        raise RuntimeError("model throttled")

    def call():
        try:
            cache.get_or_compute("k", failing)
        except RuntimeError as e:
            errors.append(str(e))

    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join()
    assert errors == ["model throttled"] * 4
    assert cache.get_or_compute("k", lambda: "ok") == ("ok", "computed")


def test_ttl_expiry():
    now = [0.0]
    cache = SingleFlightCache(ttl=10, clock=lambda: now[0])
    cache.get_or_compute("k", lambda: "v1")
    now[0] = 11
    assert cache.get_or_compute("k", lambda: "v2") == ("v2", "computed")


class CountingAnswerer:
    name = "counting"

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def answer(self, question, intent, ev):
        with self.lock:
            self.calls += 1
        time.sleep(0.2)
        return f"answer for {ev['incident']['id']}"


def test_assistant_coalesces_concurrent_identical_questions(graph):
    answerer = CountingAnswerer()
    assistant = Assistant(graph, answerer=answerer)
    barrier = threading.Barrier(16)
    out = []

    def ask(i):
        barrier.wait()
        out.append(assistant.ask("the android app dies as soon as you open it", thread_id=f"user-{i}"))

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert answerer.calls == 1
    assert {r["incident"] for r in out} == {"INC-12"}


@pytest.mark.parametrize("n", [1, 4])
def test_maxsize_evicts_oldest(n):
    cache = SingleFlightCache(maxsize=n)
    for i in range(n + 2):
        cache.get_or_compute(i, lambda i=i: i)
    assert len(cache._items) == n
