"""Check the open-source LLM's answers against the evidence, with a real model.

    ollama pull qwen2.5:1.5b
    python scripts/eval_llm.py                 # all 62 questions
    python scripts/eval_llm.py --limit 10 -v   # first 10, printing each reply
    python scripts/eval_llm.py --write         # also save every reply to data/llm_eval.json

Runs the 50 evaluation questions plus 12 follow-ups ("What caused it?", "Who should we
page?", "How do we recover?" on four incidents) through the same prompt the search service
sends, against TRACEPATH_LLM_URL (default: Ollama on localhost), and counts how many replies:

* pass the service's citation check (at least one id, every id from the evidence),
* use the three-line format,
* name the team to page (name or channel),
* include the runbook's first step (its first four words).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracepath import load_json  # noqa: E402
from tracepath.answer import OpenLLMAnswerer, is_grounded  # noqa: E402
from tracepath.graph import KnowledgeGraph  # noqa: E402

FOLLOW_UPS = [("cause", "What caused it?"), ("owner", "Who should we page?"), ("recover", "How do we recover?")]


def cases():
    out = [(q["id"], q["incident"], "overview", q["question"]) for q in load_json("eval_questions.json")]
    for inc in ("INC-01", "INC-13", "INC-28", "INC-40"):
        out += [(f"{inc}:{intent}", inc, intent, q) for intent, q in FOLLOW_UPS]
    return out


def score(text, ev):
    low = text.lower()
    team = ev["page_team"]
    first_step = " ".join(ev["runbook"]["steps"][0].lower().split()[:4])
    lines = [line.strip().lower() for line in text.splitlines() if line.strip()]
    return {
        "accepted": is_grounded(text, ev),
        "format": len(lines) == 3 and lines[0].startswith("cause:") and lines[1].startswith("page:")
        and lines[2].startswith("first steps:"),
        "team": team["name"].lower() in low or team["oncall"].lower() in low,
        "first_step": first_step in low,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--write", action="store_true", help="save the replies to data/llm_eval.json")
    args = ap.parse_args()

    llm = OpenLLMAnswerer()
    graph = KnowledgeGraph(load_json("graph.json"))
    todo = cases()[: args.limit or None]
    rows = []
    for cid, inc, intent, question in todo:
        ev = graph.evidence(inc)
        body = json.dumps(llm.request_body(question, intent, ev))
        req = urllib.request.Request(f"{llm.base_url}/chat/completions", data=body.encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=llm.timeout) as resp:
            text = json.load(resp)["choices"][0]["message"]["content"].strip()
        row = {"id": cid, "seconds": round(time.time() - t0, 1), "reply": text, **score(text, ev)}
        rows.append(row)
        if args.verbose:
            flags = " ".join(k for k in ("accepted", "format", "team", "first_step") if row[k])
            print(f"--- {cid} ({row['seconds']} s) {flags}\n{text}")

    n = len(rows)
    print(f"\nmodel {llm.model} at {llm.base_url}, {n} questions")
    for k in ("accepted", "format", "team", "first_step"):
        print(f"  {k:<11} {sum(r[k] for r in rows)}/{n}")
    print(f"  mean time   {sum(r['seconds'] for r in rows) / n:.1f} s")
    if args.write:
        out = {"model": llm.model, "run_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "questions": n,
               **{k: sum(r[k] for r in rows) for k in ("accepted", "format", "team", "first_step")}, "replies": rows}
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "llm_eval.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        print(f"saved to {path}")


if __name__ == "__main__":
    main()
