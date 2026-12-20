from tracepath import Assistant, load_json
from tracepath.evaluate import evaluate_retrieval
from tracepath.index import fts5_available
from tracepath.text import content_terms, detect_intent, expand


def test_fts5_is_used_when_available(assistant):
    assert fts5_available()
    assert assistant.retriever.engine == "sqlite-fts5"


def test_checkout_timeout_walks_graph_to_release_team_and_runbook(assistant):
    res = assistant.ask("checkout payments are timing out after 30 seconds")
    assert res["incident"] == "INC-01"
    ids = [p["id"] for p in res["evidence_path"]]
    assert ids == ["INC-01", "CHG-01", "payments-platform", "RB-01"]
    assert "pay-204" in res["answer"]


def test_held_out_questions_meet_regression_floor(assistant):
    summary, rows = evaluate_retrieval(assistant, load_json("eval_questions.json"))
    assert summary["questions"] == 50
    # Measured 47/50 with runbook in the top 3 for all 50. Guard against regressions.
    assert summary["runbook_top1"] >= 47
    assert summary["runbook_top3"] == 50


def test_python_bm25_fallback_matches_fts5(graph):
    questions = load_json("eval_questions.json")
    fts = Assistant(graph, prefer_fts5=True)
    py = Assistant(graph, prefer_fts5=False)
    assert py.retriever.engine == "python-bm25"
    for q in questions:
        terms = content_terms(q["question"])
        a = [r["id"] for r in fts.retriever.search(terms, limit=3)]
        b = [r["id"] for r in py.retriever.search(terms, limit=3)]
        assert a[0] == b[0], q["question"]


def test_intent_words_do_not_drive_search():
    # "cause" once matched an unrelated record; intent words are removed before searching.
    assert content_terms("What caused it?") == []
    assert content_terms("Who should we page?") == []
    assert detect_intent("Who should we page?") == "owner"
    assert detect_intent("users get too many requests on the login page") == "overview"


def test_synonyms_expand_plain_language():
    assert "cart" in expand(["basket"])
    assert "sms" in expand(["text"])


def test_off_topic_questions_return_no_match(assistant):
    # Sharing a single word with an incident ("three", "office") is not enough to match.
    for q in ["the printer on floor three is jammed", "what is the weather in bangalore",
              "the lights in the office are flickering"]:
        res = assistant.ask(q)
        assert res["incident"] is None, q
        assert "couldn't match" in res["answer"]
