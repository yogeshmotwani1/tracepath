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
