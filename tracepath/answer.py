"""Answer generation from graph evidence.

ExtractiveAnswerer builds a grounded answer from the evidence with no model call.
OpenLLMAnswerer asks an open-source model (Qwen2.5-1.5B-Instruct by default) through any
OpenAI-compatible chat endpoint, such as Ollama, llama.cpp's server or vLLM, to answer
using only the evidence. It falls back to the extractive answer if the call fails, the
reply cites no evidence, or it cites an id that is not in the evidence. The website shows
the same prompt for each answer.
"""
import json
import os
import re
import urllib.request


def _cite(ev, *keys):
    ids = {"incident": ev["incident"]["id"], "change": ev["change"]["id"],
           "team": ev["page_team"]["id"], "runbook": ev["runbook"]["id"]}
    return " ".join(f"[{ids[k]}]" for k in keys)


class ExtractiveAnswerer:
    name = "extractive"

    def answer(self, question, intent, ev):
        inc, chg, team, rb = ev["incident"], ev["change"], ev["page_team"], ev["runbook"]
        svc = ev["affected_service"]
        if intent == "cause":
            return f"{chg['kind'].capitalize()} {chg['label']} on {chg['service']}: {chg['summary']} {_cite(ev, 'incident', 'change')}"
        if intent == "owner":
            note = "" if chg["service"] == inc["service"] else f" The change was in {chg['service']}, not {inc['service']}."
            return (f"Page {team['name']} in {team['oncall']}. They own {chg['service']}.{note} "
                    f"{_cite(ev, 'change', 'team')}")
        if intent == "recover":
            steps = " ".join(f"{n}. {s}" for n, s in enumerate(rb["steps"], 1))
            return f"Follow {rb['id']}, {rb['title']} (v{rb.get('version', 1)}): {steps} {_cite(ev, 'runbook')}"
        if intent == "service":
            deps = ", ".join(svc.get("depends_on", [])) or "no internal services"
            where = "" if chg["service"] == svc["id"] else f" The triggering change was in {chg['service']}."
            return f"{svc['id']}: {svc['description']}. It depends on {deps}.{where} {_cite(ev, 'incident')}"
        return (f"This matches {inc['id']}, {inc['title']} ({inc['severity']}, {inc['service']}). "
                f"Cause: {chg['kind']} {chg['label']}. {chg['summary']} "
                f"Page {team['name']} ({team['oncall']}) and start {rb['id']}: {rb['steps'][0]} "
                f"{_cite(ev, 'incident', 'change', 'team', 'runbook')}")


SYSTEM_PROMPT = (
    "You are Tracepath, an incident-response assistant for on-call engineers. "
    "Use only facts from the evidence lines. Reply in exactly this format, three lines, "
    "each ending with the id of the evidence line its facts came from:\n"
    "Cause: <the change and what it broke> [CHG-id]\n"
    "Page: <the team and its channel> [CHG-id]\n"
    "First steps: <the first two runbook steps> [RB-id]"
)


def evidence_lines(ev):
    """Plain-text evidence, one line per id, so even a small model can copy the ids it cites."""
    inc, chg, rb, team = ev["incident"], ev["change"], ev["runbook"], ev["page_team"]
    owner = ev.get("changed_service") or {}
    steps = " ".join(f"{i}. {s}" for i, s in enumerate(rb["steps"], 1))
    return "\n".join([
        f"[{inc['id']}] {inc['severity']} incident on {inc['service']}: {inc['title']}. "
        f"{inc['symptoms']} Error: {inc['error']}.",
        f"[{chg['id']}] Change {chg['label']} ({chg['kind']}) on {chg['service']}"
        f" ({owner.get('description', '').lower() or 'service'}): {chg['summary']} "
        f"Owner and team to page: {team['name']} ({team['oncall']}).",
        f"[{rb['id']}] Runbook \"{rb['title']}\", version {rb['version']}. Steps: {steps}",
    ])


def build_messages(question, intent, ev):
    """Chat messages for the model; shared by the service and the browser demo."""
    user = f"Evidence:\n{evidence_lines(ev)}\n\nQuestion ({intent}): {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


CITATION = re.compile(r"\[((?:INC|CHG|RB)-\d+)\]")


def is_grounded(text, ev):
    """Keep a reply only if it cites at least one evidence id and every id it cites is real."""
    cited = set(CITATION.findall(text or ""))
    allowed = {ev[k]["id"] for k in ("incident", "change", "runbook")}
    return bool(cited) and cited <= allowed


class OpenLLMAnswerer:
    """An open-source model behind an OpenAI-compatible /chat/completions endpoint.
    Defaults suit Ollama: TRACEPATH_LLM_URL=http://localhost:11434/v1, model qwen2.5:1.5b."""
    name = "open-llm"

    def __init__(self, base_url=None, model=None, timeout=60.0, max_tokens=300, fallback=None):
        self.base_url = (base_url or os.environ.get("TRACEPATH_LLM_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("TRACEPATH_LLM_MODEL", "qwen2.5:1.5b")
        self.timeout, self.max_tokens = timeout, max_tokens
        self.fallback = fallback or ExtractiveAnswerer()
        self.calls = 0
        self.fallbacks = 0

    def request_body(self, question, intent, ev):
        return {"model": self.model, "messages": build_messages(question, intent, ev),
                "temperature": 0.0, "max_tokens": self.max_tokens, "stream": False}

    def answer(self, question, intent, ev):
        self.calls += 1
        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(self.request_body(question, intent, ev)).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {os.environ.get('TRACEPATH_LLM_KEY', 'none')}"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                text = json.load(resp)["choices"][0]["message"]["content"].strip()
            if is_grounded(text, ev):
                return text
        except Exception:  # server down, timeout or malformed reply: stay useful
            pass
        self.fallbacks += 1
        return self.fallback.answer(question, intent, ev)


def make_answerer():
    if os.environ.get("TRACEPATH_ANSWERER", "extractive") == "llm":
        return OpenLLMAnswerer()
    return ExtractiveAnswerer()
