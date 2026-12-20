import os

import pytest

from tracepath import Assistant, load_json
from tracepath.embeddings import MODEL_DIR, VectorIndex, WordPieceTokenizer
from tracepath.evaluate import evaluate_conversations, evaluate_retrieval, load_embeddings
from tracepath.text import content_terms

HAVE_MODEL = os.path.exists(os.path.join(MODEL_DIR, "tokenizer.json"))


@pytest.fixture(scope="module")
def embeddings():
    vectors, queries = load_embeddings()
    assert vectors is not None, "run scripts/build_embeddings.py"
    return vectors, queries


@pytest.mark.skipif(not HAVE_MODEL, reason="model files not present")
def test_tokenizer_matches_transformers_js():
    # Token ids produced by transformers.js 3.0.2 for the same model and sentence.
    tok = WordPieceTokenizer(os.path.join(MODEL_DIR, "tokenizer.json"))
    assert tok.encode("Forgot-password mails aren't going out!") == \
        [101, 9471, 1011, 20786, 5653, 2015, 4995, 1005, 1056, 2183, 2041, 999, 102]


@pytest.mark.skipif(not HAVE_MODEL, reason="model files not present")
def test_minilm_embeddings_are_unit_length_and_semantic():
    pytest.importorskip("onnxruntime")
    from tracepath.embeddings import MiniLMEmbedder
    e = MiniLMEmbedder()
    a, b, c = e.embed(["forgot-password mails aren't going out", "Password reset emails not sent",
                       "Customers receive the same email twice"])
    dot = lambda x, y: sum(p * q for p, q in zip(x, y))  # noqa: E731
    assert abs(dot(a, a) - 1) < 1e-4
    assert dot(a, b) > dot(a, c) + 0.2   # paraphrase beats a keyword look-alike


def test_vector_index_ranks_by_cosine():
    idx = VectorIndex({"x": [1, 0], "y": [0.6, 0.8], "z": [0, 1]})
    assert [d for d, _ in idx.search([1, 0.1])] == ["x", "y", "z"]


def test_vector_index_rejects_mixed_models():
    idx = VectorIndex({"x": [1, 0, 0]})
    with pytest.raises(ValueError):
        idx.search([1, 0])


def test_hybrid_beats_keyword_on_held_out_questions(graph, embeddings):
    vectors, queries = embeddings
    a = Assistant(graph, vectors=vectors)
    questions = load_json("eval_questions.json")
    keyword, _ = evaluate_retrieval(a, questions, "keyword", queries)
    hybrid, rows = evaluate_retrieval(a, questions, "hybrid", queries)
    # Measured: keyword 47/50, hybrid 48/50 (RRF k=60, not tuned).
    assert keyword["runbook_top1"] == 47
    assert hybrid["runbook_top1"] >= 48
    assert hybrid["runbook_top3"] == 50
    fixed = {r["id"] for r in rows if r["runbook_correct"]}
    assert {"Q-13", "Q-20"} <= fixed


def test_hybrid_includes_incidents_with_no_shared_words(graph, embeddings):
    vectors, queries = embeddings
    a = Assistant(graph, vectors=vectors)
    q = "forgot-password mails aren't going out"
    ranked = a.retriever.search(content_terms(q), limit=None, query_vector=queries[q], mode="hybrid")
    assert len(ranked) == 50 and ranked[0]["id"] == "INC-20"
    assert ranked[0]["vec_rank"] == 1


def test_hybrid_conversations(graph, embeddings):
    vectors, queries = embeddings
    summary, _ = evaluate_conversations(lambda: Assistant(graph, vectors=vectors),
                                        load_json("conversations.json"), queries)
    assert summary["correct"] >= 30  # measured 30/32 (keyword: 28/32)
