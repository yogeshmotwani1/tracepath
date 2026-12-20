# Tracepath

A conversational GraphRAG assistant for on-call engineers. Describe what is broken in
plain words and Tracepath finds the matching incident, walks the knowledge graph to the
change that caused it, the team to page and the runbook to follow, and answers with
citations. Follow-up questions ("what caused it?", "who should we page?") stay on the same
incident until you clearly move to a new one.

**Live demo: https://yogeshmotwani1.github.io/tracepath/** — the page loads this repository's Python package into your
browser with Pyodide (about 6 MB the first time, then cached). The example questions use
precomputed MiniLM vectors; the model (about 19 MB to download) loads only when you type your own
question, and until then your questions use keyword search. For each answer the page shows
the exact prompt the search service sends to its open-source LLM.

Everything here is open source: Python, SQLite FTS5, Flask, Redis Streams, onnxruntime,
Ollama, all-MiniLM-L6-v2 and Qwen2.5-1.5B-Instruct (both Apache-2.0).

Two knowledge sources:

* **Your organisation's incidents** (synthetic): 50 incidents across 15 services and 8 teams,
  with 23 runbooks. This is what drives the team to page and the runbook to follow.
* **Real public post-mortems**: 98 published post-mortems from 34 organisations (AWS,
  Cloudflare, GitHub, Google and others), taken from the Config Errors, Hardware/Power,
  Conflicts, Time and Database sections of
  [danluu/post-mortems](https://github.com/danluu/post-mortems). That list has no license,
  so Tracepath keeps the company, section and link, and its summaries are written for
  Tracepath. Every answer shows the three most similar real post-mortems with links.

## Architecture

```
          PUT /runbooks/<id>                               POST /ask
                  |                                            |
        +--------------------+    runbook-updates    +----------------------+
        |  ingest service    | --------------------> |  search service      |
        |  Flask, SQLite     |    Redis Streams      |  Flask               |
        |  versions each     |    (XADD, consumer    |  knowledge graph +   |
        |  edit, appends an  |     group, XACK)      |  FTS5 + MiniLM index |
        |  event             |                       |  single-flight cache |
        +--------------------+                       +----------------------+
                                                                |
                                                   optional open-source LLM
                                                   (Ollama, llama.cpp or vLLM)
```

* **Ingest service** (`services/ingest_service.py`, port 8001) owns runbook edits. Every
  change gets the next version number and is appended to the `runbook-updates` stream with
  XADD.
* **Search service** (`services/search_service.py`, port 8002) answers questions. It reads
  the stream through a Redis consumer group (XREADGROUP), applies an event only when its
  version is newer than the indexed one, so stale or duplicate deliveries are ignored, and
  acknowledges it (XACK) after applying. On startup it replays the whole stream (XRANGE) to
  rebuild its index, then acknowledges anything it had read but not acknowledged before.
* The Redis client is a small RESP2 implementation in `tracepath/redis_client.py`, so the
  package has no client dependency. Tests and the browser demo use a file-backed log with
  the same offset, commit and replay semantics (`TRACEPATH_BUS=file`).

## How an answer is built

1. **Hybrid search.** Keyword side: the question's intent words ("why", "who", "fix") are
   removed, the rest are stemmed and expanded with an operations thesaurus, and matched
   with SQLite FTS5 BM25 over incident and runbook documents (a pure-Python index computes
   the same BM25 formula if FTS5 is missing). Vector side: the question is embedded with
   all-MiniLM-L6-v2 (384 dimensions, quantised ONNX, run with onnxruntime and a small
   pure-Python WordPiece tokenizer that matches transformers.js token for token) and
   compared with precomputed incident embeddings by cosine similarity. The two rankings
   are combined with reciprocal rank fusion (k = 60, the standard value, not tuned).
2. **Graph signals.** An incident gets extra score when its runbook also matches the
   question, and when the question names its service ("android", "basket", "redis").
3. **Graph walk.** From the best incident: `incident -> caused_by -> change -> changed ->
   service -> owned_by -> team` and `incident -> resolved_by -> runbook`. The team to page
   is the owner of the *changed* service, which is not always the service that broke.
4. **Conversation.** Each thread keeps a focus incident. A follow-up with no problem terms
   stays on it. The best of the top three hybrid candidates is used only if the question's
   own words support it (BM25 score and at least two matching terms), so off-topic
   questions get "no match" plus the closest public post-mortems; a new question switches
   the focus only if its incident scores 1.3x higher. Small talk ("hello", "thanks", "what
   can you do?") gets a short reply naming the current incident, and a message whose words
   match neither the current incident nor any other is answered as unmatched; neither
   changes the thread's focus. Words about the answer's shape ("list down the steps in
   bullet points", "explain each in detail") never count as evidence for an incident; a
   detail request with no topic of its own expands whatever the previous answer covered.
5. **Answer.** `ExtractiveAnswerer` writes a grounded answer from the evidence. Asked for
   detail, it lays out the whole record for that topic (symptoms, error, change, team,
   every runbook step); asked for a list, it answers as one. These come straight from the
   evidence, without a model call.
   `OpenLLMAnswerer` (`TRACEPATH_ANSWERER=llm`) sends the evidence, one line per id, to
   any OpenAI-compatible chat endpoint serving an open model, by default Ollama with
   `qwen2.5:1.5b`, at temperature 0, and asks for three cited lines: cause, team to page,
   first steps. Two worked examples from made-up incidents (ids 90 and 91) show the
   format. It keeps the reply only if it cites at least one evidence id and every id it
   cites is in the evidence; otherwise, or if the call fails, it returns the extractive
   answer. The website shows this prompt for each answer but does not run a model: an
   8-bit Qwen2.5-0.5B build tested in the browser ignored the evidence and the format.
6. **Cache.** A thread-safe, single-flight cache: concurrent identical questions wait for
   one computation (one LLM call) instead of each making their own. Entries expire after a
   TTL and are cleared whenever a runbook update is applied.

## Evaluation

`python -m tracepath.evaluate` runs 50 held-out questions, one per incident, written the way
an on-call engineer would type them and avoiding the incident titles. Each mode was run
once with fixed settings; nothing was tuned on these questions.

| Search | Correct runbook first | Correct incident first | Runbook in top 3 | MRR |
| --- | --- | --- | --- | --- |
| Keyword (BM25 + graph signals), before | 47 / 50 | 47 / 50 | 50 / 50 | 0.97 |
| Vector (MiniLM embeddings only) | 48 / 50 | 47 / 50 | 50 / 50 | 0.98 |
| **Hybrid (reciprocal rank fusion), after** | **48 / 50** | 47 / 50 | 50 / 50 | 0.98 |

Conversation turns on the right incident across 8 threads: 28 / 32 with keyword search,
**30 / 32** with hybrid search.

What changed: hybrid search fixed two of keyword search's three misses ("forgot-password
mails aren't going out" and "nobody is getting the text message code to log in"), where
embeddings recognise the meaning despite little word overlap. It still misses "valid
sessions say expired, but only on a few pods" (the thesaurus groups "expired" with
certificates), and it picked up one miss from the vector side: "a partner saw another
partner's data from the API" now ranks the partner rate-limit incident first. Vector-only
search also scores 48/50, but misses a different pair (Q-10 and Q-48).

Public post-mortem search, 20 symptom-style questions: keyword 20/20 first, hybrid 20/20
first, vector-only 19/20. These questions were written by the same author as the
summaries, so they are easier than real-world phrasing; treat that result as a smoke test.

Open-source LLM answers (`python scripts/eval_llm.py`), qwen2.5:1.5b on Ollama, the 50
questions above plus 12 follow-ups, run once:

| Prompt | Passed the citation check | Three-line format | Right team to page | Runbook's first step |
| --- | --- | --- | --- | --- |
| Format with placeholders, before | 5 / 62 | 54 / 62 | 49 / 62 | 37 / 62 |
| **Instructions + two worked examples, after** | **62 / 62** | **62 / 62** | **62 / 62** | **52 / 62** |

The first prompt showed the format as `Cause: <the change and what it broke> [CHG-id]`, and
the model often copied the placeholder or wrote `[CHG-id]` literally. About 2 s per answer on
a Mac. Reading the replies, two of 62 cause lines were slightly wrong (an invented service
name, a garbled sentence); the citation check does not catch that kind of error.

Determinism note: the quantised model picks activation scales per batch, so batching texts
together changed their vectors slightly and moved the hybrid score between runs. Every
text is now embedded on its own, which is deterministic and matches transformers.js.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                   # 58 tests (the Redis tests need redis-server installed)
python -m tracepath.evaluate       # evaluation summary
./scripts/run_local.sh             # both services, on Redis Streams if redis-server is installed
curl -s localhost:8002/ask -H 'content-type: application/json' \
     -d '{"question": "checkout payments are timing out", "thread_id": "t1"}'
curl -s -X PUT localhost:8001/runbooks/RB-01 -H 'content-type: application/json' \
     -d '{"steps": ["Restore the 500 ms deadline.", "Watch p99."]}'
```

With Docker (Redis, both services, and optionally Ollama for LLM answers):

```bash
docker compose up --build
TRACEPATH_ANSWERER=llm docker compose --profile llm up --build
docker compose exec ollama ollama pull qwen2.5:1.5b
```

Step by step for a Mac: `RUN_ON_YOUR_MAC.md`.

Rebuild the data: `python scripts/build_dataset.py`, `python scripts/build_postmortems.py`,
`python scripts/build_embeddings.py`.

### API

| Service | Endpoint | Purpose |
| --- | --- | --- |
| search | `POST /ask` `{"question", "thread_id"?}` | Answer with intent, evidence path, candidates, similar post-mortems, cache status |
| search | `GET /incidents/<id>` | Evidence for one incident |
| search | `GET /health` | Engine, search mode, consumer and cache stats |
| search | `POST /admin/replay` | Replay the stream from the beginning |
| ingest | `GET /runbooks`, `GET /runbooks/<id>` | Current runbooks |
| ingest | `PUT /runbooks/<id>` `{"title"?, "use_when"?, "steps"?}` | New version and event |

## Tests

58 pytest tests cover keyword, vector and hybrid retrieval and their regression floors,
FTS5/Python parity, tokenizer parity with transformers.js, intent handling, small talk, detail and list requests, follow-ups and
topic switches, the single-flight cache (16 concurrent identical requests make one call),
versioned events, stale-event handling, offset commits, replay after restart, the Redis
Streams transport and both services against a real redis-server, both services through
their REST APIs, post-mortem search and fallback, and the open-source LLM client over HTTP
against a local OpenAI-compatible server, including replies that cite invented ids or copy
the worked example.

## Known limitations

* The organisation's incidents and the evaluation questions are synthetic and written by
  the same author, so the evaluation is not fully independent.
* Retrieval misses paraphrases that neither the thesaurus nor the embeddings cover (see
  above). Off-topic text that shares two words with an incident can still match.
* A small open model can still write a wrong sentence next to a correct citation; the
  citation check catches missing and invented ids, not every wrong claim. The extractive
  answer stays the default.
* The tests run the LLM client against a stub server; `scripts/eval_llm.py` checks a real
  model.
* Conversation state lives in the search service's memory.

## Layout

```
tracepath/   text, graph, index, embeddings, retrieval, postmortems, conversation, answer,
             cache, events, redis_client, store, evaluate
services/    ingest_service.py, search_service.py (Flask)
data/        graph.json, eval_questions.json, conversations.json (scripts/build_dataset.py)
             postmortems.json, postmortem_questions.json (scripts/build_postmortems.py)
             embeddings_minilm.json (scripts/build_embeddings.py)
models/      all-MiniLM-L6-v2 quantised ONNX model and tokenizer (Apache-2.0)
tests/       pytest suite
web/         web.py, the browser entry point used by the live demo
index.html, site/   the live demo (GitHub Pages)
```
