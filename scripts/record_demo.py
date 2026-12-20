"""Record the example conversation the website shows before Python has loaded.

    python scripts/record_demo.py

Replays the questions through the same Web wrapper the browser uses and writes
data/demo_transcript.json.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "web")]

from web import Web  # noqa: E402

QUESTIONS = [
    "people hitting pay are stuck on a spinner for half a minute and then it errors",
    "What caused it?",
    "Who should we page?",
    "How do we recover?",
]


def main():
    web = Web()
    turns = [json.loads(web.ask(q, "example", None)) for q in QUESTIONS]
    with open(os.path.join(ROOT, "data", "demo_transcript.json"), "w", encoding="utf-8") as f:
        json.dump(turns, f, indent=1, ensure_ascii=False)
    for t in turns:
        print(f"{t['question']}\n  -> {t['incident']} ({t['intent']}, {t['retrieval']})")


if __name__ == "__main__":
    main()
