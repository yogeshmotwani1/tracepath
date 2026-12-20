import pytest

from tracepath import Assistant, load_json
from tracepath.evaluate import load_embeddings, load_postmortems
from tracepath.postmortems import evaluate_postmortems


@pytest.fixture(scope="module")
def pm_parts():
    vectors, queries, pm_vectors = load_embeddings(with_postmortems=True)
    return vectors, queries, load_postmortems(pm_vectors=pm_vectors)


def test_dataset_is_real_and_linked():
    data = load_json("postmortems.json")
    entries = data["postmortems"]
    assert data["source"] == "https://github.com/danluu/post-mortems"
    assert len(entries) == 98 and len({e["id"] for e in entries}) == 98
    assert all(e["url"].startswith("http") and 20 < len(e["summary"]) < 320 for e in entries)
    assert len({e["company"] for e in entries}) >= 30


def test_postmortem_search_keyword_and_hybrid(pm_parts):
    _, queries, index = pm_parts
    questions = load_json("postmortem_questions.json")
    keyword, _ = evaluate_postmortems(index, questions, "keyword")
    hybrid, _ = evaluate_postmortems(index, questions, "hybrid", queries)
    # Measured: keyword 20/20 first, hybrid 20/20 first. These questions were written by the
    # same author as the summaries, so they are easier than real-world phrasing.
    assert keyword["top3"] == 20 and hybrid["top3"] == 20


def test_answers_include_similar_public_postmortems(graph, pm_parts):
    vectors, queries, index = pm_parts
    a = Assistant(graph, vectors=vectors, postmortems=index)
    q = "people hitting pay are stuck on a spinner for half a minute and then it errors"
    res = a.ask(q, "t", query_vector=queries[q])
    assert res["incident"] == "INC-01"
    similar = res["similar_postmortems"]
    assert len(similar) == 3 and all(s["url"].startswith("http") for s in similar)


def test_unmatched_question_falls_back_to_public_postmortems(graph, pm_parts):
    vectors, _, index = pm_parts
    a = Assistant(graph, postmortems=index)
    res = a.ask("lightning knocked out power in the data center")
    assert res["incident"] is None
    assert res["similar_postmortems"][0]["company"] == "Google"
    res = a.ask("a leap second made our go service panic")
    assert res["incident"] is None and res["similar_postmortems"][0]["company"] == "Cloudflare"
    assert "public post-mortems" in res["answer"]
