// Tracepath live demo: loads the tracepath Python package into Pyodide and drives it.
// Example questions use precomputed MiniLM vectors; the model itself (transformers.js, model
// file from this repo) is downloaded only when a visitor types their own question;
// the LLM prompt panel shows what the service sends to its open-source LLM.
{
  const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/";
  const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
  // The plain CPU build of onnxruntime-web that transformers.js 4.3.2 ships with: 2.7 MB instead
  // of 5.5 MB for the default WebGPU-capable build, and the same embeddings to five decimals.
  const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/";
  const RB = "RB-01";
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const TYPE_CLASS = { incident: "c-incident", change: "c-change", team: "c-team", runbook: "c-runbook" };
  const KIND = { incident: "Incident", change: "Caused by", team: "Team to page", runbook: "Runbook" };
  const EXAMPLES = [
    "people hitting pay are stuck on a spinner for half a minute and then it errors",
    "What caused it?", "Who should we page?", "How do we recover?",
    "separately, the android app dies as soon as you open it. why?",
    "partners are being throttled even though their traffic is low",
  ];

  let web = null;            // Python Web instance once the runtime is ready
  let thread = "t" + Date.now().toString(36);
  let manifest = null;
  let transcript = [];
  let T = null;              // transformers.js
  let embed = null;          // question -> 384-d vector
  let embedState = "idle";     // idle -> loading -> ready | failed
  let embedPromise = null;
  let embedMB = 0;             // megabytes of the model downloaded so far
  let pyInfo = null;           // {version, engine} once Python is ready
  let last = null;           // last answered {question, incident, intent}

  const setStatus = (text, cls) => {
    const s = $("status"); s.className = "status" + (cls ? " " + cls : ""); s.querySelector("span").textContent = text;
  };

  // ---- chat -----------------------------------------------------------------------
  function citeType(id) {
    if (id.startsWith("INC-")) return "incident";
    if (id.startsWith("CHG-")) return "change";
    if (id.startsWith("RB-")) return "runbook";
    return "team";
  }

  // Split "[ID]" citations into coloured chips; everything else stays plain text.
  function renderLine(text, into) {
    for (const part of text.split(/(\[[A-Za-z0-9-]+\])/g)) {
      const m = part.match(/^\[([A-Za-z0-9-]+)\]$/);
      if (m) into.append(el("span", "cite " + TYPE_CLASS[citeType(m[1])], m[1]));
      else if (part) into.append(document.createTextNode(part));
    }
  }

  // One paragraph per line; runs of "- " or "1. " lines become a bulleted or numbered list.
  function renderAnswer(text, into) {
    let list = null;
    for (const line of text.split("\n")) {
      const m = line.match(/^(-|\d+\.) (.*)$/);
      if (m) {
        const tag = m[1] === "-" ? "ul" : "ol";
        if (!list || list.tagName.toLowerCase() !== tag) { list = el(tag, "ans"); into.append(list); }
        const li = el("li"); renderLine(m[2], li); list.append(li);
      } else {
        list = null;
        const p = el("div", "ans"); renderLine(line, p); into.append(p);
      }
    }
  }

  function addUser(q) { $("msgs").append(el("div", "msg user", q)); }
  function addSys(t) { $("msgs").append(el("div", "msg sys", t)); }

  function addBot(res) {
    const m = el("div", "msg bot");
    renderAnswer(res.answer, m);
    const bits = [res.intent + (res.detail ? " in detail" : res.bullets ? " as a list" : "")];
    if (res.incident) bits.push(res.switched ? "switched to " + res.incident : res.incident);
    if (res.cache && res.cache !== "none") bits.push("cache " + res.cache);
    m.append(el("span", "meta", bits.join(" · ")));
    $("msgs").append(m);
    $("msgs").scrollTop = $("msgs").scrollHeight;
  }

  function showEvidence(res) {
    const line = $("line");
    line.replaceChildren();
    if (!res.evidence_path || !res.evidence_path.length) {
      line.className = "line empty";
      $("evTitle").textContent = "No matching incident";
    } else {
      line.className = "line";
      $("evTitle").textContent = "Graph walk for " + res.incident;
      for (const node of res.evidence_path) {
        const li = el("li", TYPE_CLASS[node.type]);
        li.append(el("span", "k", KIND[node.type]), el("span", "id", node.id), el("span", "t", node.label));
        line.append(li);
      }
    }
    const c = $("cands"); c.replaceChildren();
    if (res.candidates && res.candidates.length) {
      c.append(el("h4", null, "Top candidates by score"));
      const max = res.candidates[0].score || 1;
      for (const cand of res.candidates) {
        const row = el("div", "bar");
        const track = el("span"); const fill = el("b"); fill.style.width = (100 * cand.score / max).toFixed(1) + "%";
        track.append(fill);
        row.append(el("span", null, cand.id), track, el("span", null, cand.score.toFixed(1)));
        c.append(row);
      }
    }
    const pms = $("pms"); pms.replaceChildren();
    if (res.similar_postmortems && res.similar_postmortems.length) {
      pms.append(el("h4", null, res.incident ? "Similar public post-mortems" : "Closest public post-mortems"));
      for (const p of res.similar_postmortems) {
        const a = el("a", "pm"); a.href = p.url; a.target = "_blank"; a.rel = "noopener";
        a.append(el("b", null, `${p.company} · ${p.section}`), document.createTextNode(p.summary));
        pms.append(a);
      }
    }
    const kv = $("kv"); kv.replaceChildren();
    const pairs = [["search", res.retrieval], ["intent", res.intent], ["engine", res.engine], ["cache", res.cache]];
    if (res.runbook_version) pairs.push(["runbook", "v" + res.runbook_version]);
    for (const [k, v] of pairs) { const s = el("span", null, k + " "); s.append(el("b", null, v || "–")); kv.append(s); }
  }

  // Embed the question in the browser when the model is ready (hybrid search); questions
  // from the evaluation set reuse their precomputed vectors.
  async function askPy(q, t) {
    let vec = null;
    if (!web.has_vector(q)) {
      if (embed) { try { vec = JSON.stringify(await embed(q)); } catch (e) { vec = null; } }
      else wantEmbedder();   // answer now with keyword search; hybrid from the next question
    }
    return JSON.parse(web.ask(q, t, vec));
  }

  async function ask(q) {
    q = q.trim();
    if (!q || !web) return;
    addUser(q);
    const res = await askPy(q, thread);
    addBot(res);
    if (res.intent !== "chat") showEvidence(res);   // small talk leaves the evidence panel alone
    // Detail and list answers come straight from the evidence, so they have no LLM prompt.
    if (res.incident && !res.detail && !res.bullets) { last = { question: q, incident: res.incident, intent: res.intent }; showPrompt(); }
  }

  function renderChips() {
    const box = $("chips"); box.replaceChildren();
    for (const q of EXAMPLES) {
      const b = el("button", null, q); b.type = "button"; b.disabled = !web;
      b.addEventListener("click", () => ask(q));
      box.append(b);
    }
  }

  // ---- event log demo -------------------------------------------------------------
  function refreshLog() {
    if (!web) return;
    const s = JSON.parse(web.status(RB));
    $("storeV").textContent = "v" + s.store_version;
    $("sApplied").textContent = s.stats.applied;
    $("sStale").textContent = s.stats.stale_ignored;
    $("sIdx").textContent = "v" + s.indexed_version;
    const rows = $("logRows"); rows.replaceChildren();
    if (!s.log.length) {
      const tr = el("tr"); const td = el("td", "note", "No events yet."); td.colSpan = 4; tr.append(td); rows.append(tr);
    }
    for (const r of s.log) {
      const tr = el("tr", r.offset === s.committed - 1 ? "committed" : null);
      tr.append(el("td", null, String(r.offset)), el("td", null, r.key), el("td", null, "v" + r.version), el("td", null, r.first_step));
      rows.append(tr);
    }
    $("commitNote").textContent = `Search service has committed offset ${s.committed}` +
      (s.restarts ? ` · restarted ${s.restarts}×, last start replayed the whole log` : "") + ".";
  }

  function loadSteps() {
    const rb = JSON.parse(web.runbook(RB));
    $("rbTitle").textContent = `${rb.id} · ${rb.title}`;
    $("steps").value = rb.steps.join("\n");
  }

  const consume = () => setTimeout(() => { web.poll(); refreshLog(); }, 600);

  function wireLog() {
    $("publish").addEventListener("click", () => {
      const steps = $("steps").value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (!steps.length) return;
      web.edit_runbook(RB, JSON.stringify(steps));
      refreshLog(); consume();
    });
    $("stale").addEventListener("click", () => { web.send_stale(RB); refreshLog(); consume(); });
    $("restart").addEventListener("click", () => {
      const r = JSON.parse(web.restart());
      refreshLog();
      $("fixOut").textContent = `Search service restarted with a fresh index and replayed ${r.replayed} event${r.replayed === 1 ? "" : "s"} from the log.`;
    });
    $("askFix").addEventListener("click", async () => {
      const t = "log-demo-" + Date.now();
      await askPy("people hitting pay are stuck on a spinner for half a minute and then it errors", t);
      const res = await askPy("How do we recover?", t);
      const out = $("fixOut"); out.replaceChildren(); renderAnswer(res.answer, out);
    });
  }

  // ---- evaluation and tests -------------------------------------------------------
  function renderEval(result, live) {
    const modes = result.modes || { keyword: result.retrieval };
    const labels = { keyword: "Keyword (before)", vector: "Vector only", hybrid: "Hybrid (after)" };
    const box = $("modes"); box.replaceChildren();
    for (const [m, r] of Object.entries(modes)) {
      const row = el("div", "mode" + (m === "hybrid" ? " best" : ""));
      const track = el("span", "track"); const fill = el("b"); fill.style.width = (100 * r.runbook_top1 / r.questions) + "%"; track.append(fill);
      row.append(el("span", null, labels[m] || m), track, el("span", null, `${r.runbook_top1}/${r.questions}`));
      box.append(row);
    }
    const k = modes.keyword, h = modes.hybrid || modes.keyword;
    $("f1").textContent = modes.hybrid ? `${k.runbook_top1} → ${h.runbook_top1}` : `${k.runbook_top1}/${k.questions}`;
    const conv = result.conversation_by_mode;
    if (conv && conv.hybrid) $("f2").textContent = `${conv.keyword.correct} → ${conv.hybrid.correct}`;
    $("evalTitle").textContent = modes.hybrid
      ? `Hybrid search puts the right runbook first for ${h.runbook_top1} of ${h.questions} questions, up from ${k.runbook_top1}`
      : `The right runbook ranks first for ${k.runbook_top1} of ${k.questions} questions`;
    const kw = {};
    for (const q of result.questions_keyword || []) kw[q.id] = q;
    const rows = $("qRows"); rows.replaceChildren();
    const cell = (q) => q ? el("td", "res " + (q.runbook_correct ? "y" : "n"), q.runbook_correct ? q.top_runbook : `${q.top_runbook} (miss)`) : el("td", null, "–");
    for (const q of result.questions) {
      const tr = el("tr");
      tr.append(el("td", null, q.id.replace("Q-", "")), el("td", null, q.question), el("td", null, q.gold_runbook),
        cell(kw[q.id]), cell(q));
      rows.append(tr);
    }
    if (result.postmortems && result.postmortems.hybrid) {
      const p = result.postmortems;
      $("pmEval").textContent = `Post-mortem search on ${p.keyword.questions} symptom-style questions: keyword ${p.keyword.top1}/${p.keyword.questions} first, hybrid ${p.hybrid.top1}/${p.hybrid.questions} first, all in the top 3. The questions and summaries share an author, so treat this as a smoke test.`;
    }
    $("evalNote").textContent = live
      ? `Re-ran just now in your browser on ${result.engine} with precomputed question embeddings: keyword ${k.runbook_top1}/50, hybrid ${h.runbook_top1}/50.`
      : `Showing the recorded run (${result.generated_at}, ${result.engine}, ${result.embedding_model || "no embeddings"}).`;
  }

  // ---- real post-mortems ----------------------------------------------------------
  function renderPostmortems(data) {
    const list = $("pmList"), cards = [];
    for (const p of data.postmortems) {
      const c = el("article", "pmcard");
      const h = el("header"); h.append(el("span", null, p.company), el("span", null, p.section));
      const a = el("a", null, "Read the post-mortem"); a.href = p.url; a.target = "_blank"; a.rel = "noopener";
      c.append(h, el("span", null, p.summary), a);
      c.dataset.text = `${p.company} ${p.section} ${p.summary}`.toLowerCase();
      cards.push(c); list.append(c);
    }
    const update = () => {
      const words = $("pmFilter").value.toLowerCase().split(/\s+/).filter(Boolean);
      let n = 0;
      for (const c of cards) { const show = words.every((w) => c.dataset.text.includes(w)); c.hidden = !show; n += show; }
      $("pmCount").textContent = `${n} of ${cards.length} shown`;
    };
    $("pmFilter").addEventListener("input", update);
    update();
  }

  function renderTests(t) {
    $("testsTitle").textContent = `${t.passed} of ${t.total} tests pass`;
    $("testsNote").textContent = `Recorded from pytest on Python ${t.python}, ${t.run_at}. The suite runs the two Flask services, the event log and the cache with real threads, which a browser tab cannot.`;
    const groups = {};
    for (const x of t.tests) (groups[x.file] ||= []).push(x);
    const grid = $("tgrid"); grid.replaceChildren();
    for (const [file, list] of Object.entries(groups)) {
      const box = el("div"); box.append(el("h3", null, file));
      const ul = el("ul");
      for (const x of list) { const li = el("li", x.status); li.append(el("i"), el("span", null, x.name.replace(/^test_/, "").replaceAll("_", " "))); ul.append(li); }
      box.append(ul); grid.append(box);
    }
  }

  // ---- code viewer ----------------------------------------------------------------
  async function showFile(item, btn) {
    for (const b of $("files").children) b.setAttribute("aria-current", "false");
    btn.setAttribute("aria-current", "true");
    $("fname").textContent = item.name;
    $("fview").textContent = "Loading…";
    try { $("fview").textContent = await (await fetch(item.path)).text(); }
    catch (e) { $("fview").textContent = "Could not load this file."; }
  }

  function renderFiles() {
    const box = $("files"); box.replaceChildren();
    manifest.show.forEach((item, i) => {
      const b = el("button", null, item.name); b.type = "button"; b.setAttribute("role", "tab");
      b.addEventListener("click", () => showFile(item, b));
      box.append(b);
      if (i === 0) showFile(item, b);
    });
  }

  async function copyText(text, btn) {
    try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
    catch (e) { btn.textContent = "Select and copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1600);
  }

  // ---- boot -----------------------------------------------------------------------
  function loadScript(src) {
    return new Promise((ok, fail) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = () => fail(new Error("could not load " + src)); document.head.append(s); });
  }

  async function boot() {
    const t0 = performance.now();
    setStatus("Downloading the Python runtime (Pyodide, about 6 MB)…");
    await loadScript(PYODIDE + "pyodide.js");
    const py = await loadPyodide({ indexURL: PYODIDE });
    setStatus("Loading SQLite into Python…");
    await py.loadPackage("sqlite3");
    setStatus(`Loading the Tracepath package (${manifest.python.length} files)…`);
    const texts = await Promise.all(manifest.python.map((p) => fetch(p).then((r) => { if (!r.ok) throw new Error(p); return r.text(); })));
    manifest.python.forEach((p, i) => {
      const dir = "/app/" + p.split("/").slice(0, -1).join("/");
      py.FS.mkdirTree(dir);
      py.FS.writeFile("/app/" + p, texts[i]);
    });
    setStatus("Building the knowledge graph and FTS5 index…");
    py.runPython("import sys; sys.path[:0] = ['/app', '/app/web']; import web");
    web = py.pyimport("web").web;
    // Give the live runtime the example thread so follow-ups continue it.
    for (const res of transcript) web.ask(res.question, res.thread_id);
    const status = JSON.parse(web.status(RB));
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    pyInfo = { version: py.version, engine: status.engine };
    setStatus(live() + ` · ready in ${secs} s`, "ok");
    // Fetch the model right away only on a fast connection; otherwise when the visitor starts typing.
    const net = navigator.connection;
    if (net && !net.saveData && net.downlink >= 5) wantEmbedder();
    $("q").addEventListener("focus", wantEmbedder, { once: true });
    for (const id of ["askBtn", "publish", "stale", "askFix", "restart", "rerun"]) $(id).disabled = false;
    const lastRes = transcript[transcript.length - 1];
    last = { question: lastRes.question, incident: lastRes.incident, intent: lastRes.intent };
    showPrompt();
    renderChips(); loadSteps(); refreshLog();
    addSys("Live now. Continue this thread or start a new one.");
  }

  async function transformers() {
    if (!T) {
      T = await import(TRANSFORMERS);
      T.env.allowLocalModels = true;
      // A path keeps the tokenizer check on this site, including GitHub Pages subpaths.
      T.env.localModelPath = new URL("models/", location.href).pathname;
      T.env.allowRemoteModels = false;
      T.env.backends.onnx.wasm.wasmPaths = { mjs: ORT + "ort-wasm-simd-threaded.mjs", wasm: ORT + "ort-wasm-simd-threaded.wasm" };
    }
    return T;
  }

  function live() {
    return `Live: Python ${pyInfo.version} in your browser · ${pyInfo.engine} · ` + (
      embedState === "ready" ? "hybrid search with MiniLM embeddings" :
      embedState === "loading" ? `hybrid search for the examples · loading MiniLM for your own questions (${embedMB} MB of about 23)` :
      embedState === "idle" ? "hybrid search for the examples · MiniLM loads when you type your own question" :
      "hybrid search for the examples · keyword search for your own questions (MiniLM could not load)");
  }

  function wantEmbedder() {
    if (!embedPromise) {
      embedState = "loading";
      if (pyInfo) setStatus(live(), "ok");
      embedPromise = loadEmbedder().then(() => { if (pyInfo) setStatus(live(), "ok"); });
    }
    return embedPromise;
  }

  // MiniLM from this repository (models/minilm), the same file the Python service uses.
  async function loadEmbedder() {
    try {
      await transformers();
      const fe = await T.pipeline("feature-extraction", "minilm", {
        dtype: "q8", local_files_only: true, device: "wasm",
        progress_callback: (p) => {
          if (p.status === "progress" && p.file && p.file.endsWith(".onnx")) {
            const mb = Math.round((p.loaded || 0) / 1e6);
            if (mb !== embedMB) { embedMB = mb; if (pyInfo && embedState === "loading") setStatus(live(), "ok"); }
          }
        },
      });
      embed = async (q) => Array.from((await fe(q, { pooling: "mean", normalize: true })).data);
      await embed("warm up");
      embedState = "ready";
    } catch (e) {
      console.warn("Embedding model unavailable, using keyword search:", e);
      embedState = "failed";
    }
  }

  // The messages the search service sends to the open-source LLM for the current answer.
  function showPrompt() {
    if (!web || !last) return;
    const msgs = JSON.parse(web.llm_messages(last.question, last.incident, last.intent));
    const label = (m, i) => i === 0 ? "SYSTEM" : i === msgs.length - 1 ? "THIS QUESTION" :
      m.role === "user" ? "WORKED EXAMPLE (made-up incident)" : "EXAMPLE ANSWER";
    $("promptText").textContent = msgs.map((m, i) => label(m, i) + "\n" + m.content).join("\n\n");
    $("promptFor").textContent = last.incident;
  }

  async function start() {
    $("askForm").addEventListener("submit", (e) => { e.preventDefault(); const q = $("q").value; $("q").value = ""; ask(q); });
    $("newThread").addEventListener("click", () => {
      thread = "t" + Date.now().toString(36);
      $("msgs").replaceChildren(); addSys(web ? "New thread." : "New thread. The runtime is still loading.");
    });
    $("rerun").addEventListener("click", () => {
      $("rerun").disabled = true; $("evalNote").textContent = "Running 50 questions and 8 threads…";
      setTimeout(() => { renderEval(JSON.parse(web.run_eval()), true); $("rerun").disabled = false; }, 30);
    });
    $("copyCmd").addEventListener("click", (e) => copyText($("cmdText").textContent, e.currentTarget));
    $("copyFile").addEventListener("click", (e) => copyText($("fview").textContent, e.currentTarget));
    wireLog();
    renderChips();

    manifest = await (await fetch("site/manifest.json")).json();
    renderFiles();
    let evalRes, tests;
    let pmData;
    [transcript, evalRes, tests, pmData] = await Promise.all(
      ["data/demo_transcript.json", "data/eval_results.json", "data/test_results.json", "data/postmortems.json"]
        .map((p) => fetch(p).then((r) => r.json())));
    renderPostmortems(pmData);
    addSys("Example thread, answered by this code before you arrived.");
    for (const res of transcript) { addUser(res.question); addBot(res); }
    showEvidence(transcript[transcript.length - 1]);
    thread = transcript[0].thread_id;
    renderEval(evalRes, false);
    renderTests(tests);
    // Show RB-01 from the dataset while Python loads; the live store takes over after boot.
    fetch("data/graph.json").then((r) => r.json()).then((g) => {
      const rb = g.runbooks.find((x) => x.id === RB);
      if (rb && !web) { $("rbTitle").textContent = `${rb.id} · ${rb.title}`; $("steps").value = rb.steps.join("\n"); }
    });

    try { await boot(); }
    catch (e) {
      setStatus("The Python runtime could not start here (" + e.message + "). The recorded results below are real.", "err");
    }
  }

  start();
}
