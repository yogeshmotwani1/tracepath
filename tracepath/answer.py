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


def _steps(rb, bullets):
    return "\n".join(f"{'-' if bullets else f'{n}.'} {step}" for n, step in enumerate(rb["steps"], 1))


class ExtractiveAnswerer:
    """Grounded answers built from the evidence alone. detail=True lays out the whole record
    for the topic asked about; bullets=True asks for a list."""
    name = "extractive"

    def answer(self, question, intent, ev, detail=False, bullets=False):
        if detail or (bullets and intent != "recover"):
            return self._detailed(intent, ev, bullets)
        inc, chg, team, rb = ev["incident"], ev["change"], ev["page_team"], ev["runbook"]
        svc = ev["affected_service"]
        if intent == "cause":
            return f"{chg['kind'].capitalize()} {chg['label']} on {chg['service']}: {chg['summary']} {_cite(ev, 'incident', 'change')}"
        if intent == "owner":
            note = "" if chg["service"] == inc["service"] else f" The change was in {chg['service']}, not {inc['service']}."
            return (f"Page {team['name']} in {team['oncall']}. They own {chg['service']}.{note} "
                    f"{_cite(ev, 'change', 'team')}")
        if intent == "recover":
            return (f"Follow {rb['id']}, {rb['title']} (v{rb.get('version', 1)}): {_cite(ev, 'runbook')}\n"
                    f"{_steps(rb, bullets)}")
        if intent == "service":
            deps = ", ".join(svc.get("depends_on", [])) or "no internal services"
            where = "" if chg["service"] == svc["id"] else f" The triggering change was in {chg['service']}."
            return f"{svc['id']}: {svc['description']}. It depends on {deps}.{where} {_cite(ev, 'incident')}"
        return (f"This matches {inc['id']}, {inc['title']} ({inc['severity']}, {inc['service']}). "
                f"Cause: {chg['kind']} {chg['label']}. {chg['summary']} "
                f"Page {team['name']} ({team['oncall']}) and start {rb['id']}: {rb['steps'][0]} "
                f"{_cite(ev, 'incident', 'change', 'team', 'runbook')}")

    def _detailed(self, intent, ev, bullets):
        """Everything the record holds about the topic, one fact per line."""
        inc, chg, team, rb = ev["incident"], ev["change"], ev["page_team"], ev["runbook"]
        svc, changed = ev["affected_service"], ev.get("changed_service") or ev["affected_service"]
        change = f"{chg['kind']} {chg['label']} on {chg['service']}"
        where = ("The change was in the service that failed." if chg["service"] == inc["service"] else
                 f"The change was in {chg['service']}; the failure showed in {inc['service']}.")
        runbook = (f"Runbook {rb['id']}, {rb['title']} (v{rb.get('version', 1)}) {_cite(ev, 'runbook')}\n"
                   + (f"Use it when: {rb['use_when']}\n" if rb.get("use_when") else "")
                   + _steps(rb, bullets))
        if intent == "recover":
            return "\n".join([
                runbook,
                f"Why it applies: {inc['id']} ({inc['title']}) was caused by {change}. {chg['summary']} "
                f"{_cite(ev, 'incident', 'change')}",
                f"Who runs it: {team['name']} in {team['oncall']}. {_cite(ev, 'team')}",
                "That is everything the runbook records; it has no further notes per step.",
            ])
        if intent == "cause":
            return "\n".join([
                f"Cause of {inc['id']}: {change} ({chg.get('date', 'date not recorded')}) {_cite(ev, 'change')}",
                f"- What changed: {chg['summary']}",
                f"- What it broke: {inc['symptoms']} ({inc['severity']} on {inc['service']})",
                f"- Error seen: {inc['error']} {_cite(ev, 'incident')}",
                f"- Where: {where}",
            ])
        if intent == "owner":
            lines = [f"Page {team['name']} in {team['oncall']} {_cite(ev, 'team')}",
                     f"- Why them: they own {chg['service']}, where {chg['kind']} {chg['label']} was made. {_cite(ev, 'change')}"]
            other = ev.get("affected_team")
            if other and other["id"] != team["id"]:
                lines.append(f"- Also tell {other['name']} ({other['oncall']}): they own {inc['service']}, where the failure showed.")
            lines.append(f"- {changed['id']}: {changed['description']}")
            return "\n".join(lines)
        if intent == "service":
            deps = ", ".join(svc.get("depends_on", [])) or "no internal services"
            return "\n".join([
                f"{svc['id']}: {svc['description']} {_cite(ev, 'incident')}",
                f"- Owned by: {ev.get('affected_team', team)['name']}",
                f"- Depends on: {deps}",
                f"- Triggering change: {change}. {where}",
            ])
        return "\n".join([
            f"{inc['id']}, {inc['title']} {_cite(ev, 'incident')}",
            f"- Severity and service: {inc['severity']} on {inc['service']} ({svc['description']}), {inc.get('date', '')}".rstrip(", "),
            f"- What users see: {inc['symptoms']}",
            f"- Error: {inc['error']}",
            f"- Cause: {change}. {chg['summary']} {_cite(ev, 'change')}",
            f"- Page: {team['name']} in {team['oncall']}; they own {chg['service']}. {_cite(ev, 'team')}",
            runbook,
        ])


SYSTEM_PROMPT = "\n".join([
    "You are Tracepath, an incident-response assistant for on-call engineers. Answer from the evidence lines only. Always write exactly these three lines, whatever the question, and nothing else.",
    "Line 1 starts with \"Cause:\". Name the change from the CHG line, with its label and service, and say what it broke. End the line with that CHG line's id in square brackets.",
    "Line 2 starts with \"Page:\". Give the team and the channel from the CHG line. End the line with that CHG line's id in square brackets.",
    "Line 3 starts with \"First steps:\". Give the first two steps from the RB line. End the line with that RB line's id in square brackets.",
    "Copy each id exactly as it appears at the start of its evidence line.",
])

# Two worked examples from made-up incidents (ids 90 and 91, which no real evidence uses).
# Without them qwen2.5:1.5b copied the format's placeholders or left out the ids; with them
# every reply in a 62-question run passed the citation check. A reply that copies an
# example cites an id that is not in the evidence, so the citation check rejects it.
EXAMPLES = [
    {"role": "user", "content": (
        "Evidence:\n"
        "[INC-90] SEV2 incident on loyalty: Points not credited after purchase. Customers see no loyalty points for orders placed since 09:00. Error: points job skipped: missing tier field.\n"
        "[CHG-90] Change loy-31 (release) on loyalty-api (loyalty points and tiers): The release renamed the tier field, so the points job skipped every order. Owner and team to page: Loyalty (#loyalty-oncall).\n"
        "[RB-90] Runbook \"Backfill a skipped batch job\", version 1. Steps: 1. Roll back the release that broke the job. 2. Re-run the job for the missed window. 3. Verify totals against orders. 4. Add an alarm on skipped records.\n"
        "\n"
        "Question (overview): customers aren't getting points for what they bought"
    )},
    {"role": "assistant", "content": (
        "Cause: Release loy-31 on loyalty-api renamed the tier field, so the points job skipped every order [CHG-90]\n"
        "Page: Loyalty in #loyalty-oncall [CHG-90]\n"
        "First steps: Roll back the release that broke the job, then re-run the job for the missed window [RB-90]"
    )},
    {"role": "user", "content": (
        "Evidence:\n"
        "[INC-91] SEV2 incident on reviews: Product reviews fail to load. The reviews widget shows an error on every product page. Error: connection refused: reviews-db:5432.\n"
        "[CHG-91] Change cfg-rev-4 (config) on reviews-api (customer product reviews): A config push pointed the service at a retired database host. Owner and team to page: Catalogue (#catalogue-oncall).\n"
        "[RB-91] Runbook \"Revert a bad configuration\", version 1. Steps: 1. Revert the config to the previous version. 2. Restart the service. 3. Check the error rate. 4. Add a check for host names in config reviews.\n"
        "\n"
        "Question (owner): who should we page?"
    )},
    {"role": "assistant", "content": (
        "Cause: Config change cfg-rev-4 on reviews-api pointed the service at a retired database host [CHG-91]\n"
        "Page: Catalogue in #catalogue-oncall [CHG-91]\n"
        "First steps: Revert the config to the previous version, then restart the service [RB-91]"
    )},
]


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
    return [{"role": "system", "content": SYSTEM_PROMPT}, *EXAMPLES, {"role": "user", "content": user}]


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

    def answer(self, question, intent, ev, detail=False, bullets=False):
        if detail or bullets:
            # The model's three-line format cannot hold the full record or a list: answer
            # those from the evidence directly, without a model call.
            return self.fallback.answer(question, intent, ev, detail=detail, bullets=bullets)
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
