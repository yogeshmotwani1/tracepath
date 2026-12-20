from tracepath import Assistant, load_json
from tracepath.evaluate import evaluate_conversations


def test_follow_ups_stay_on_the_same_incident(assistant):
    t = "thread-1"
    first = assistant.ask("people hitting pay are stuck on a spinner for half a minute and then it errors", t)
    assert first["incident"] == "INC-01"
    cause = assistant.ask("What caused it?", t)
    owner = assistant.ask("Who should we page?", t)
    fix = assistant.ask("How do we recover?", t)
    assert {cause["incident"], owner["incident"], fix["incident"]} == {"INC-01"}
    assert cause["intent"] == "cause" and "pay-204" in cause["answer"]
    assert owner["intent"] == "owner" and "#payments-oncall" in owner["answer"]
    assert fix["intent"] == "recover" and "800 ms" in fix["answer"]


def test_new_topic_switches_focus(assistant):
    t = "thread-2"
    assistant.ask("customers say their order confirmation mail shows up hours later", t)
    switched = assistant.ask("separately, the android app dies as soon as you open it. why?", t)
    assert switched["incident"] == "INC-12" and switched["switched"]
    assert assistant.ask("who owns that?", t)["incident"] == "INC-12"


def test_threads_are_independent(assistant):
    assistant.ask("some customers got their money back twice", "a")
    assistant.ask("the android app dies as soon as you open it", "b")
    assert assistant.ask("what changed?", "a")["incident"] == "INC-03"
    assert assistant.ask("what changed?", "b")["incident"] == "INC-12"


def test_owner_answer_points_at_team_that_owns_the_change(assistant):
    # INC-01 hit checkout, but the release was in payments-gateway.
    res = assistant.ask("people hitting pay are stuck on a spinner for half a minute and then it errors", "x")
    res = assistant.ask("who should we page?", "x")
    assert "Payments Platform" in res["answer"] and "not checkout" in res["answer"]


def test_conversation_eval_runs(graph):
    summary, rows = evaluate_conversations(lambda: Assistant(graph), load_json("conversations.json"))
    assert summary["turns"] == 32
    assert summary["correct"] >= 28  # measured 28/32; misses follow the retrieval misses


def test_small_talk_gets_a_reply_not_an_incident(assistant):
    res = assistant.ask("hello", "chat")
    assert res["intent"] == "chat" and res["incident"] is None and res["answer"].startswith("Hi!")
    assistant.ask("people hitting pay are stuck on a spinner for half a minute and then it errors", "chat")
    for msg in ("hello", "thanks!", "ok", "what can you do?"):
        res = assistant.ask(msg, "chat")
        assert res["incident"] is None and "INC-01" in res["answer"] and "Cause:" not in res["answer"]
    assert assistant.ask("What caused it?", "chat")["incident"] == "INC-01"


def test_unrelated_message_is_unmatched_but_keeps_the_thread(assistant):
    assistant.ask("people hitting pay are stuck on a spinner for half a minute and then it errors", "lunch")
    res = assistant.ask("what's for lunch", "lunch")
    assert res["incident"] is None and "Still on INC-01" in res["answer"]
    assert assistant.ask("is it fixed?", "lunch")["incident"] == "INC-01"
    assert assistant.ask("tell me more", "lunch")["incident"] == "INC-01"


PAY = "people hitting pay are stuck on a spinner for half a minute and then it errors"


def test_list_request_stays_on_the_incident(assistant):
    assistant.ask(PAY, "list")
    assistant.ask("How do we recover?", "list")
    res = assistant.ask("list down all steps in bullet points please", "list")
    assert res["incident"] == "INC-01" and not res["switched"] and res["bullets"]
    assert [line for line in res["answer"].split("\n") if line.startswith("- ")][0].startswith("- Restore")
    assert res["answer"].count("\n- ") == 4


def test_detail_follows_the_previous_topic(assistant):
    assistant.ask(PAY, "detail")
    assistant.ask("How do we recover?", "detail")
    res = assistant.ask("explain each in detail", "detail")
    assert res["intent"] == "recover" and res["detail"] and "Use it when:" in res["answer"]
    assert "4. Watch p99 latency" in res["answer"] and "Payments Platform" in res["answer"]
    assistant.ask("what caused it?", "detail")
    res = assistant.ask("explain that in detail", "detail")
    assert res["intent"] == "cause" and "- Error seen: upstream request timeout" in res["answer"]


def test_more_detail_on_an_overview_gives_the_full_record(assistant):
    assistant.ask(PAY, "full")
    res = assistant.ask("more detail please", "full")
    assert res["incident"] == "INC-01" and res["intent"] == "overview"
    for part in ("- What users see:", "- Error:", "- Cause: release pay-204", "- Page: Payments Platform", "Runbook RB-01"):
        assert part in res["answer"]
