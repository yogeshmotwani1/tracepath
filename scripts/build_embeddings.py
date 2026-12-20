"""Embed every incident (and the evaluation questions) with all-MiniLM-L6-v2.

Writes data/embeddings_minilm.json:
  vectors  incident id -> 384-d unit vector of the same text the keyword index uses
  queries  question text -> vector, for every evaluation question and conversation turn,
           so the browser can re-run the evaluation without loading the model 80 times

Run:  python scripts/build_embeddings.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tracepath import load_json  # noqa: E402
from tracepath.embeddings import MiniLMEmbedder  # noqa: E402
from tracepath.index import incident_document  # noqa: E402


def main():
    graph = load_json("graph.json")
    changes = {c["id"]: c for c in graph["changes"]}
    services = {s["id"]: s for s in graph["services"]}
    embedder = MiniLMEmbedder()

    ids, texts = [], []
    for inc in graph["incidents"]:
        title, body = incident_document(inc, changes[inc["change"]], services[inc["service"]])
        ids.append(inc["id"])
        texts.append(f"{title}. {body}")
    vectors = dict(zip(ids, embedder.embed(texts)))

    pms = load_json("postmortems.json")["postmortems"]
    pm_vectors = dict(zip([p["id"] for p in pms],
                          embedder.embed([f"{p['company']}. {p['summary']}" for p in pms])))

    questions = [q["question"] for q in load_json("eval_questions.json")]
    turns = [t["question"] for c in load_json("conversations.json") for t in c["turns"]]
    pm_questions = [q["question"] for q in load_json("postmortem_questions.json")]
    unique = list(dict.fromkeys(questions + turns + pm_questions))
    queries = dict(zip(unique, embedder.embed(unique)))

    rnd = lambda d: {k: [round(x, 5) for x in v] for k, v in d.items()}  # noqa: E731
    out = {"model": embedder.name, "dimensions": embedder.dimensions,
           "vectors": rnd(vectors), "postmortems": rnd(pm_vectors), "queries": rnd(queries)}
    path = os.path.join(ROOT, "data", "embeddings_minilm.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(vectors)} incidents, {len(pm_vectors)} post-mortems and {len(queries)} questions embedded -> {path}")


if __name__ == "__main__":
    main()
