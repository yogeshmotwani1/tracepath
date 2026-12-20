"""OpenLLMAnswerer over real HTTP against a local OpenAI-compatible stub server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tracepath import Assistant
from tracepath.answer import EXAMPLES, SYSTEM_PROMPT, OpenLLMAnswerer, build_messages

Q = "checkout payments are timing out after 30 seconds"


@pytest.fixture
def llm_server():
    state = {"reply": "Release pay-204 removed the client deadline [INC-01] [CHG-01].", "status": 200, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "body": body})
            payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": state["reply"]}}]}).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/v1"
    yield state
    server.shutdown()


def test_request_and_grounded_reply(graph, llm_server):
    answerer = OpenLLMAnswerer(base_url=llm_server["url"], model="qwen2.5:1.5b")
    res = Assistant(graph, answerer=answerer).ask(Q)
    assert res["answer"].startswith("Release pay-204") and res["answerer"] == "open-llm"
    req = llm_server["requests"][0]
    assert req["path"] == "/v1/chat/completions"
    assert req["body"]["model"] == "qwen2.5:1.5b" and req["body"]["temperature"] == 0.0
    assert req["body"]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "INC-01" in req["body"]["messages"][-1]["content"]


def test_falls_back_on_server_error(graph, llm_server):
    llm_server["status"] = 500
    answerer = OpenLLMAnswerer(base_url=llm_server["url"])
    res = Assistant(graph, answerer=answerer).ask(Q)
    assert "pay-204" in res["answer"] and answerer.fallbacks == 1


def test_falls_back_when_reply_cites_nothing(graph, llm_server):
    llm_server["reply"] = "Probably DNS."
    answerer = OpenLLMAnswerer(base_url=llm_server["url"])
    res = Assistant(graph, answerer=answerer).ask(Q)
    assert "[INC-01]" in res["answer"] and answerer.fallbacks == 1


def test_falls_back_when_reply_cites_an_unknown_id(graph, llm_server):
    llm_server["reply"] = "Cause: release pay-204 [CHG-01]\nFirst steps: restart the ledger [RB-09]"
    answerer = OpenLLMAnswerer(base_url=llm_server["url"])
    res = Assistant(graph, answerer=answerer).ask(Q)
    assert "RB-09" not in res["answer"] and "[RB-01]" in res["answer"] and answerer.fallbacks == 1


def test_falls_back_when_reply_copies_the_worked_example(graph, llm_server):
    llm_server["reply"] = EXAMPLES[1]["content"]
    answerer = OpenLLMAnswerer(base_url=llm_server["url"])
    res = Assistant(graph, answerer=answerer).ask(Q)
    assert "loy-31" not in res["answer"] and "pay-204" in res["answer"] and answerer.fallbacks == 1


def test_example_ids_never_appear_in_real_evidence(graph):
    ids = {n["id"] for k in ("incidents", "changes", "runbooks") for n in graph[k]}
    assert not ids & {"INC-90", "CHG-90", "RB-90", "INC-91", "CHG-91", "RB-91"}


def test_falls_back_when_no_server(graph):
    answerer = OpenLLMAnswerer(base_url="http://127.0.0.1:9/v1", timeout=1)
    res = Assistant(graph, answerer=answerer).ask(Q)
    assert "pay-204" in res["answer"] and answerer.fallbacks == 1


def test_messages_are_shared_with_the_browser(graph):
    a = Assistant(graph)
    ev = a.graph.evidence("INC-01")
    msgs = build_messages("How do we recover?", "recover", ev)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    lines = msgs[-1]["content"].split("\n")
    assert [l[:8] for l in lines[1:4]] == ["[INC-01]", "[CHG-01]", "[RB-01] "]
    assert "#payments-oncall" in lines[2] and "per-attempt deadline (800 ms)" in lines[3]


def test_detail_and_list_requests_skip_the_model(graph, llm_server):
    answerer = OpenLLMAnswerer(base_url=llm_server["url"])
    assistant = Assistant(graph, answerer=answerer)
    assistant.ask(Q, "d")
    sent = len(llm_server["requests"])
    res = assistant.ask("more detail please", "d")
    assert len(llm_server["requests"]) == sent and "- What users see:" in res["answer"]
    assert answerer.fallbacks == 0
