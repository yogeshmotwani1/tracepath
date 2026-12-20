# Run Tracepath on your Mac

About 15 minutes. Do this yourself before interviews so you can say you ran it.

## 0. One-time setup

```bash
brew install python@3.12 redis      # Python and a Redis server
brew install ollama                 # optional: open-source LLM server
```

## 1. Tests, evaluation and both services on Redis Streams

```bash
cd tracepath                        # the repository
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                    # 58 passed
python -m tracepath.evaluate        # keyword 47/50, hybrid 48/50
./scripts/run_local.sh              # starts redis-server, ingest (:8001) and search (:8002)
```

In a second terminal:

```bash
J='content-type: application/json'
curl -s localhost:8002/health | python3 -m json.tool          # "retrieval": "hybrid"
curl -s localhost:8002/ask -H "$J" -d '{"question": "checkout payments are timing out", "thread_id": "t1"}' | python3 -m json.tool

# Edit a runbook: the event goes through Redis Streams to the search service
curl -s -X PUT localhost:8001/runbooks/RB-01 -H "$J" -d '{"steps": ["Restore the 500 ms deadline.", "Watch p99."]}'
sleep 1
curl -s localhost:8002/ask -H "$J" -d '{"question": "How do we recover?", "thread_id": "t1"}' | python3 -m json.tool   # runbook_version 2

redis-cli XLEN runbook-updates                                 # 1
redis-cli XPENDING runbook-updates search-service              # 0 pending: acknowledged
```

## 2. Open-source LLM answers (Ollama + Qwen2.5)

```bash
ollama serve &                       # if the Ollama app is not already running
ollama pull qwen2.5:1.5b
# stop run_local.sh (Ctrl-C), then:
TRACEPATH_ANSWERER=llm ./scripts/run_local.sh
curl -s localhost:8002/ask -H 'content-type: application/json' \
  -d '{"question": "people hitting pay are stuck on a spinner for half a minute", "thread_id": "l1"}' | python3 -m json.tool
```

It worked if the answer is three lines from the model, `Cause: ... [CHG-01]`,
`Page: ...` and `First steps: ... [RB-01]`. If it starts with "This matches INC-01", the
call failed or the reply did not cite the evidence, and the service fell back to the
extractive answer; check that `ollama list` shows the model. Try a few questions before
you rely on it, or run all 62 at once:

```bash
python scripts/eval_llm.py --write     # about 2 minutes; saves every reply to data/llm_eval.json
```

A larger model (`TRACEPATH_LLM_MODEL=qwen2.5:3b`) gives better wording
if your Mac can run it.

## 3. Optional: Docker

```bash
docker compose up --build                                   # Redis, ingest, search
TRACEPATH_ANSWERER=llm docker compose --profile llm up --build
docker compose exec ollama ollama pull qwen2.5:1.5b
```

## 4. Put it on GitHub with a live page

```bash
brew install gh && gh auth login          # once
./scripts/publish_github.sh <your-github-username>
```

The script fills in the repository and live-page links, creates the public repository
`tracepath`, pushes it and turns on GitHub Pages. After a minute or two, open
`https://<your-github-username>.github.io/tracepath/`: the status line should turn green
and say "hybrid search with MiniLM embeddings".
