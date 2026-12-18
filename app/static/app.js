"use strict";
const $ = (id) => document.getElementById(id);
const state = { docs: [], selected: new Set(), busy: false, mode: "extractive", sources: [] };
const labels = { hybrid: "Hybrid", vector: "Vector", keyword: "Keyword" };
const make = (tag, className, content) => {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (content !== undefined) el.textContent = content;
  return el;
};
async function request(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed. Please check the input.");
  return data;
}
function feedback(text, error = false) {
  $("upload-message").textContent = text;
  $("upload-message").classList.toggle("error", error);
}
async function refresh(selectNew = true) {
  const [docs, status] = await Promise.all([request("/api/documents"), request("/api/status")]);
  const previous = new Set(state.docs.map(d => d.id));
  state.docs = docs;
  state.selected = new Set([...state.selected].filter(id => docs.some(d => d.id === id)));
  if (selectNew) docs.filter(d => !previous.has(d.id)).forEach(d => state.selected.add(d.id));
  $("doc-count").textContent = status.documents;
  $("stat-docs").textContent = status.documents;
  $("stat-chunks").textContent = status.chunks;
  $("model-pill").replaceChildren(make("span", "live-dot"), document.createTextNode(status.answers === "ollama" ? "Ollama LLM" : "Offline · Extractive"));
  $("mode-note").textContent = status.answers === "ollama"
    ? "LLM-generated answers may contain errors. Verify all cited evidence."
    : "Offline mode extracts source sentences; enable Ollama for generated answers. Embeddings: " + status.embeddings + ".";
  state.mode = status.answers;
  renderDocs();
}
function renderDocs() {
  const list = $("documents");
  list.replaceChildren();
  if (!state.docs.length) {
    list.append(make("p", "empty-list", "Your documents will appear here."));
    return;
  }
  for (const doc of state.docs) {
    const row = make("div", "doc-row");
    const check = make("input");
    check.type = "checkbox"; check.checked = state.selected.has(doc.id);
    check.setAttribute("aria-label", "Include " + doc.filename);
    check.addEventListener("change", () => check.checked ? state.selected.add(doc.id) : state.selected.delete(doc.id));
    const body = make("div", "doc-title", doc.filename);
    body.title = doc.filename;
    body.append(make("span", "doc-meta", doc.chunks + " chunks"));
    const del = make("button", "delete", "×");
    del.type = "button"; del.title = "Remove " + doc.filename;
    del.setAttribute("aria-label", del.title);
    del.addEventListener("click", async () => {
      if (!confirm("Remove " + doc.filename + " from your knowledge base?")) return;
      try { await request("/api/documents/" + doc.id, {method: "DELETE"}); await refresh(); feedback("Document removed."); }
      catch (err) { feedback(err.message, true); }
    });
    row.append(check, body, del); list.append(row);
  }
}
async function uploadFiles(files) {
  if (!files.length) return;
  let added = 0, duplicates = 0, errors = [];
  feedback("Indexing documents…");
  for (const file of files) {
    const form = new FormData(); form.append("file", file);
    try {
      const result = await request("/api/documents", {method: "POST", body: form});
      result.duplicate ? duplicates++ : added++;
    } catch (e) { errors.push(file.name + ": " + e.message); }
  }
  await refresh();
  feedback([added ? added + " document(s) indexed." : "", duplicates ? duplicates + " duplicate(s) skipped." : "", ...errors].filter(Boolean).join(" "), !!errors.length);
}
function renderSources(sources) {
  state.sources = sources;
  const list = $("source-list"); list.replaceChildren();
  $("source-summary").textContent = sources.length ? sources.length + " passages retrieved for the selected answer." : "No matching passages.";
  if (!sources.length) {
    const empty = make("div", "source-empty");
    empty.append(make("div", "", "▤"), make("strong", "", "No evidence"), make("p", "", "Try a different question or document filter."));
    list.append(empty); return;
  }
  sources.forEach((source, i) => {
    const card = make("article", "source"); card.id = "source-" + (i + 1);
    const top = make("div", "source-title");
    const name = make("div", "source-name", source.filename);
    const location = source.filename.toLowerCase().endsWith(".pdf") ? "Page " + source.page : "Text section";
    name.append(make("span", "source-location", location + " · Chunk " + (source.position + 1)));
    top.append(make("span", "source-num", String(i + 1)), name);
    const body = make("p", "source-body", source.text);
    const score = make("div", "score-label"); score.append(make("span", "", "Relative relevance"), make("strong", "", source.score.toFixed(2)));
    const bar = make("div", "bar"); const fill = make("span"); fill.style.width = Math.max(0, Math.min(100, source.score * 100)) + "%"; bar.append(fill);
    card.append(top, body, score, bar); list.append(card);
  });
}
function showCitation(number, sources) {
  renderSources(sources);
  const card = $("source-" + number);
  if (card) {
    card.classList.add("highlight");
    card.scrollIntoView({block: "nearest", behavior: "smooth"});
  }
}
function addMessage(kind, text, result = null) {
  const feed = $("chat-feed");
  const welcome = $("welcome"); if (welcome) welcome.hidden = true;
  const entry = make("div", "message " + kind);
  if (kind === "assistant" && result) {
    entry.append(make("span", "answer-label", result.status === "answered" ? "DocuMind" : "Insufficient evidence"));
    const content = make("div", "answer-text");
    text.split(/(\[\d+\])/).forEach(part => {
      if (/^\[\d+\]$/.test(part)) {
        const n = Number(part.slice(1,-1));
        if (n >= 1 && n <= result.sources.length) {
          const citation = make("button", "citation", part); citation.type = "button";
          citation.addEventListener("click", () => showCitation(n, result.sources)); content.append(citation); return;
        }
      }
      content.append(document.createTextNode(part));
    });
    entry.append(content, make("p", "meta", labels[result.retrieval_mode] + " retrieval · " + result.retrieval_ms.toFixed(1) + " ms · " + result.sources.length + " sources"));
  } else { entry.textContent = text; }
  feed.append(entry); feed.scrollTop = feed.scrollHeight;
  return entry;
}
async function ask(question) {
  question = question.trim();
  if (!question || state.busy) return;
  if (!state.docs.length || !state.selected.size) {
    feedback("Upload or select at least one document first.", true); return;
  }
  state.busy = true; $("send").disabled = true; $("question").value = "";
  addMessage("user", question);
  const loading = addMessage("assistant", "Retrieving relevant passages…");
  try {
    const result = await request("/api/query", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, mode: $("mode").value, top_k: Number($("top-k").value), document_ids: state.selected.size === state.docs.length ? null : [...state.selected]})});
    loading.remove(); addMessage("assistant", result.answer, result); renderSources(result.sources);
    $("stat-latency").textContent = result.retrieval_ms.toFixed(1) + " ms";
  } catch (error) { loading.remove(); addMessage("error", error.message); }
  finally { state.busy = false; $("send").disabled = false; $("question").focus(); }
}
$("file-input").addEventListener("change", async (event) => {
  try { await uploadFiles([...event.target.files]); } catch (err) { feedback(err.message, true); } finally { event.target.value = ""; }
});
$("drop-zone").addEventListener("dragover", event => {event.preventDefault(); $("drop-zone").classList.add("dragover");});
$("drop-zone").addEventListener("dragleave", () => $("drop-zone").classList.remove("dragover"));
$("drop-zone").addEventListener("drop", async event => {
  event.preventDefault(); $("drop-zone").classList.remove("dragover");
  try { await uploadFiles([...event.dataTransfer.files]); } catch (err) { feedback(err.message, true); }
});
$("demo-button").addEventListener("click", async () => {
  $("demo-button").disabled = true;
  try { await request("/api/demo", {method:"POST"}); await refresh(); feedback("Sample knowledge base ready."); }
  catch (err) { feedback(err.message, true); } finally { $("demo-button").disabled = false; }
});
$("select-all").addEventListener("click", () => {state.selected = new Set(state.docs.map(d => d.id)); renderDocs();});
$("query-form").addEventListener("submit", event => {event.preventDefault(); ask($("question").value);});
$("question").addEventListener("keydown", event => {if (event.key === "Enter" && !event.shiftKey) {event.preventDefault(); ask($("question").value);}});
$("mode").addEventListener("change", () => {$("stat-mode").textContent = labels[$("mode").value];});
$("suggestions").addEventListener("click", event => {const btn = event.target.closest("button"); if (btn) {$("question").value = btn.dataset.question; $("question").focus();}});
$("clear-chat").addEventListener("click", () => {
  if (state.busy) return;
  $("chat-feed").querySelectorAll(".message").forEach(e => e.remove());
  $("welcome").hidden = false; $("stat-latency").textContent = "—"; renderSources([]);
});
refresh().catch(error => feedback(error.message, true));
