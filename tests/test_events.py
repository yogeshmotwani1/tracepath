from tracepath import Assistant
from tracepath.events import TOPIC, FileLogBus, RunbookEvent, RunbookIndexer


def event(version, first_step):
    return RunbookEvent("RB-01", version, "Bound retry time on an upstream client",
                        "Timeouts and retry storms.", [first_step, "Watch p99 latency."])


def ask_fix(assistant):
    assistant.ask("people hitting pay are stuck on a spinner for half a minute and then it errors", "t")
    return assistant.ask("How do we recover?", "t")


def test_newer_version_changes_the_answer(tmp_path, graph):
    bus = FileLogBus(str(tmp_path))
    a = Assistant(graph)
    idx = RunbookIndexer(a, bus)
    bus.publish(TOPIC, "RB-01", event(2, "Restore the 500 ms deadline.").to_dict())
    assert idx.poll_once() == 1
    res = ask_fix(a)
    assert "500 ms" in res["answer"] and res["runbook_version"] == 2


def test_stale_and_duplicate_events_are_ignored(tmp_path, graph):
    bus = FileLogBus(str(tmp_path))
    a = Assistant(graph)
    idx = RunbookIndexer(a, bus)
    for v, step in [(3, "Version three step."), (2, "Old version two step."), (3, "Duplicate of three.")]:
        bus.publish(TOPIC, "RB-01", event(v, step).to_dict())
    idx.poll_once()
    assert idx.stats == {"applied": 1, "stale_ignored": 2, "replays": 0}
    assert "Version three step." in ask_fix(a)["answer"]


def test_offsets_are_committed(tmp_path, graph):
    bus = FileLogBus(str(tmp_path))
    bus.publish(TOPIC, "RB-01", event(2, "Step.").to_dict())
    idx = RunbookIndexer(Assistant(graph), bus)
    idx.poll_once()
    again = RunbookIndexer(Assistant(graph), bus)
    assert again.consumer.committed() == 1
    assert again.poll_once() == 0


def test_restart_rebuilds_index_by_replaying_the_log(tmp_path, graph):
    bus = FileLogBus(str(tmp_path))
    bus.publish(TOPIC, "RB-01", event(2, "Restore the 500 ms deadline.").to_dict())
    bus.publish(TOPIC, "RB-01", event(3, "Restore the 650 ms deadline.").to_dict())
    first = Assistant(graph)
    RunbookIndexer(first, bus).replay()
    assert "650 ms" in ask_fix(first)["answer"]

    # A fresh process starts from the seed data, then replays the topic.
    restarted = Assistant(graph)
    assert "800 ms" in ask_fix(restarted)["answer"]
    idx = RunbookIndexer(restarted, bus)
    assert idx.replay() == 2
    res = ask_fix(restarted)
    assert "650 ms" in res["answer"] and res["runbook_version"] == 3


def test_update_invalidates_cached_answers(tmp_path, graph):
    bus = FileLogBus(str(tmp_path))
    a = Assistant(graph)
    idx = RunbookIndexer(a, bus)
    before = ask_fix(a)
    bus.publish(TOPIC, "RB-01", event(2, "New first step.").to_dict())
    idx.poll_once()
    after = ask_fix(a)
    assert before["answer"] != after["answer"] and after["cache"] == "computed"
