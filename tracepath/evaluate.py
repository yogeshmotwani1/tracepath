"""Evaluate retrieval and conversation handling.

Retrieval: for each of the 50 held-out questions, does the correct runbook (and incident)
rank first? Measured for keyword search (BM25 + graph signals), vector search (MiniLM
embeddings) and hybrid search (reciprocal rank fusion of the two, k=60).
Conversation: across 8 multi-turn threads, does the assistant stay on the right incident
for follow-ups and switch when the topic changes?

    python -m tracepath.evaluate            # comparison table
    python -m tracepath.evaluate --write    # also writes data/eval_results.json
"""
import json
import os
import sys
import time

from . import DATA_DIR, Assistant, load_json
from .embeddings import VectorIndex
from .postmortems import PostmortemIndex, evaluate_postmortems
from .text import content_terms

MODES = ("keyword", "vector", "hybrid")


def load_embeddings(data_dir=None, with_postmortems=False):
    path = os.path.join(data_dir or DATA_DIR, "embeddings_minilm.json")
    if not os.path.exists(path):
        return (None, {}, None) if with_postmortems else (None, {})
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    vectors, queries = VectorIndex(data["vectors"]), data.get("queries", {})
    if with_postmortems:
        pm = VectorIndex(data["postmortems"]) if "postmortems" in data else None
        return vectors, queries, pm
    return vectors, queries


def load_postmortems(prefer_fts5=True, data_dir=None, pm_vectors=None):
    path = os.path.join(data_dir or DATA_DIR, "postmortems.json")
    if not os.path.exists(path):
        return None
    return PostmortemIndex(load_json("postmortems.json", data_dir), prefer_fts5, pm_vectors)


def evaluate_retrieval(assistant, questions, mode="keyword", queries=None):
    rows = []
    for q in questions:
        qv = (queries or {}).get(q["question"]) if mode != "keyword" else None
        ranked = assistant.retriever.search(content_terms(q["question"]), limit=None,
                                            query_vector=qv, mode=mode)
        runbooks = []
        for r in ranked:
            if r["runbook"] not in runbooks:
                runbooks.append(r["runbook"])
        top = ranked[0] if ranked else None
        rb_rank = runbooks.index(q["runbook"]) + 1 if q["runbook"] in runbooks else None
        inc_rank = next((i + 1 for i, r in enumerate(ranked) if r["id"] == q["incident"]), None)
        rows.append({
            "id": q["id"], "question": q["question"],
            "gold_incident": q["incident"], "gold_runbook": q["runbook"],
            "top_incident": top["id"] if top else None,
            "top_runbook": top["runbook"] if top else None,
            "runbook_rank": rb_rank, "incident_rank": inc_rank,
            "runbook_correct": rb_rank == 1, "incident_correct": inc_rank == 1,
        })
    n = len(rows)
    summary = {
        "mode": mode, "questions": n,
        "runbook_top1": sum(r["runbook_correct"] for r in rows),
        "incident_top1": sum(r["incident_correct"] for r in rows),
        "runbook_top3": sum(1 for r in rows if r["runbook_rank"] and r["runbook_rank"] <= 3),
        "runbook_mrr": round(sum(1 / r["runbook_rank"] for r in rows if r["runbook_rank"]) / n, 3),
    }
    return summary, rows


def evaluate_conversations(make_assistant, threads, queries=None):
    rows = []
    for t in threads:
        assistant = make_assistant()
        for k, turn in enumerate(t["turns"]):
            qv = (queries or {}).get(turn["question"])
            res = assistant.ask(turn["question"], thread_id=t["id"], query_vector=qv)
            rows.append({"thread": t["id"], "turn": k + 1, "question": turn["question"],
                         "expected": turn["incident"], "got": res["incident"],
                         "intent": res["intent"], "correct": res["incident"] == turn["incident"]})
    return {"turns": len(rows), "correct": sum(r["correct"] for r in rows)}, rows


def run(prefer_fts5=True, data_dir=None):
    graph = load_json("graph.json", data_dir)
    questions = load_json("eval_questions.json", data_dir)
    threads = load_json("conversations.json", data_dir)
    vectors, queries, pm_vectors = load_embeddings(data_dir, with_postmortems=True)
    keyword = Assistant(graph, prefer_fts5=prefer_fts5)
    hybrid = Assistant(graph, prefer_fts5=prefer_fts5, vectors=vectors) if vectors else None

    modes, rows_by_mode = {}, {}
    for mode in MODES:
        if mode != "keyword" and hybrid is None:
            continue
        modes[mode], rows_by_mode[mode] = evaluate_retrieval(hybrid or keyword, questions, mode, queries)
    convo = {"keyword": evaluate_conversations(lambda: Assistant(graph, prefer_fts5=prefer_fts5), threads)}
    if hybrid:
        convo["hybrid"] = evaluate_conversations(
            lambda: Assistant(graph, prefer_fts5=prefer_fts5, vectors=vectors), threads, queries)
    best = "hybrid" if "hybrid" in modes else "keyword"
    pm_result = None
    pm_index = load_postmortems(prefer_fts5, data_dir, pm_vectors)
    if pm_index is not None:
        pm_questions = load_json("postmortem_questions.json", data_dir)
        pm_result = {m: evaluate_postmortems(pm_index, pm_questions, m, queries)[0]
                     for m in (("keyword", "vector", "hybrid") if pm_vectors else ("keyword",))}
        pm_result["count"] = len(pm_index.entries)
    return {
        "postmortems": pm_result,
        "engine": keyword.retriever.engine,
        "embedding_model": "all-MiniLM-L6-v2" if vectors else None,
        "generated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "modes": modes,
        "retrieval": modes[best],
        "conversation": convo[best][0],
        "conversation_by_mode": {m: c[0] for m, c in convo.items()},
        "questions": rows_by_mode[best],
        "questions_keyword": rows_by_mode["keyword"],
        "turns": convo[best][1],
    }


def main(argv=None):
    argv = argv or sys.argv[1:]
    result = run(prefer_fts5="--python-bm25" not in argv)
    print(f"engine: {result['engine']}   embeddings: {result['embedding_model']}")
    print(f"{'mode':<8} {'runbook@1':>10} {'incident@1':>11} {'runbook@3':>10} {'MRR':>6}")
    for mode, r in result["modes"].items():
        print(f"{mode:<8} {r['runbook_top1']:>7}/{r['questions']} {r['incident_top1']:>8}/{r['questions']}"
              f" {r['runbook_top3']:>7}/{r['questions']} {r['runbook_mrr']:>6}")
    for mode, c in result["conversation_by_mode"].items():
        print(f"conversation turns on the right incident ({mode}): {c['correct']}/{c['turns']}")
    if result["postmortems"]:
        pm = result["postmortems"]
        print(f"public post-mortems ({pm['count']}): " + ", ".join(
            f"{m} {r['top1']}/{r['questions']} first, {r['top3']}/{r['questions']} top 3"
            for m, r in pm.items() if m != "count"))
    for row in result["questions"]:
        if not row["runbook_correct"]:
            print(f"  miss {row['id']}: {row['question']!r} -> {row['top_incident']} {row['top_runbook']}"
                  f" (gold {row['gold_incident']} {row['gold_runbook']}, rank {row['runbook_rank']})")
    for row in result["turns"]:
        if not row["correct"]:
            print(f"  turn miss {row['thread']}#{row['turn']}: {row['question']!r} -> {row['got']} (want {row['expected']})")
    if "--write" in argv:
        out = os.path.join(DATA_DIR, "eval_results.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        print(f"wrote {out}")
    return result


if __name__ == "__main__":
    main()
