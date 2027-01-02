"use strict";

// JobLens frontend: plain JavaScript, no framework. It calls the three staged API endpoints:
//   POST /v1/resume/parse   -> profile
//   POST /v1/jobs/search    -> ranked jobs
//   POST /v1/jobs/{id}/fit  -> matched / missing skills (loaded when the user asks for it)
// Text from the API (job postings especially) is untrusted, so it is only ever inserted with
// textContent, never as HTML.

const API = "/v1";
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const LIMITS = { skills: 40, target_roles: 3, domains: 5 };

const state = {
  profile: null,          // {skills, experience_level, target_roles, domains}
  fit: new Map(),         // job_id -> fit response, cleared whenever the profile or results change
  busy: false,
};

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---------------------------------------------------------------- API calls
function errorMessage(status, body) {
  const detail = body && body.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join("; ");
  return `Something went wrong (error ${status}).`;
}

async function api(path, options = {}, timeoutMs = 60000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(API + path, { ...options, signal: controller.signal });
    let body = null;
    try { body = await res.json(); } catch (_) { /* the reply was not JSON */ }
    if (!res.ok) throw new Error(errorMessage(res.status, body));
    return body;
  } catch (err) {
    if (err.name === "AbortError") throw new Error("The request took too long. Please try again.");
    if (err instanceof TypeError) throw new Error("Could not reach the server. Is it running?");
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

const postJson = (path, payload, timeoutMs) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }, timeoutMs);

// ---------------------------------------------------------------- status and errors
let statusTimer = null;

function showStatus(text) {
  clearInterval(statusTimer);
  const box = $("status");
  const started = Date.now();
  const paint = () => { box.textContent = `${text} ${Math.floor((Date.now() - started) / 1000)}s`; };
  box.hidden = false;
  paint();
  statusTimer = setInterval(paint, 1000);
}

function hideStatus() {
  clearInterval(statusTimer);
  $("status").hidden = true;
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = false;
}

function clearError() {
  $("error").hidden = true;
}

function setBusy(busy) {
  state.busy = busy;
  $("submit-btn").disabled = busy;
  $("update-btn").disabled = busy;
}

// ---------------------------------------------------------------- upload
function checkFile(file) {
  if (!file) return "Please choose a PDF file first.";
  const looksLikePdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
  if (!looksLikePdf) return "Please upload a PDF file.";
  if (file.size > MAX_UPLOAD_BYTES) return "The file is too large (maximum 5 MB).";
  return null;
}

function updateFileLabel() {
  const file = $("file").files[0];
  $("file-label").textContent = file
    ? `${file.name} (${(file.size / 1024).toFixed(0)} KB)`
    : "Drop a PDF here or click to choose one (max 5 MB)";
}

async function onSubmit(event) {
  event.preventDefault();
  if (state.busy) return;
  clearError();

  const file = $("file").files[0];
  const problem = checkFile(file);
  if (problem) { showError(problem); return; }

  setBusy(true);
  try {
    showStatus("Reading your resume…");
    const form = new FormData();
    form.append("file", file);
    state.profile = await api("/resume/parse", { method: "POST", body: form }, 90000);
    renderProfile();
    await runSearch();
  } catch (err) {
    showError(err.message);
  } finally {
    hideStatus();
    setBusy(false);
  }
}

// ---------------------------------------------------------------- profile editor
function renderProfile() {
  $("profile-section").hidden = false;
  $("level").value = state.profile.experience_level;
  document.querySelectorAll(".chip-editor").forEach(renderChips);
}

function renderChips(editor) {
  const key = editor.dataset.key;
  const list = editor.querySelector(".chips");
  list.replaceChildren();
  state.profile[key].forEach((value, index) => {
    const item = el("li", "chip");
    const remove = el("button", null, "×");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${value}`);
    remove.addEventListener("click", () => {
      state.profile[key].splice(index, 1);
      renderChips(editor);
    });
    item.append(el("span", null, value), remove);
    list.append(item);
  });
}

function addValue(editor, input) {
  const key = editor.dataset.key;
  const value = input.value.replace(/\s+/g, " ").trim();
  if (!value) return;
  const list = state.profile[key];
  if (list.some((v) => v.toLowerCase() === value.toLowerCase())) { input.value = ""; return; }
  if (list.length >= LIMITS[key]) {
    showError(`You can have at most ${LIMITS[key]} entries here. Remove one first.`);
    return;
  }
  clearError();
  list.push(value);
  input.value = "";
  renderChips(editor);
}

function wireEditors() {
  document.querySelectorAll(".chip-editor").forEach((editor) => {
    const input = editor.querySelector("input");
    editor.querySelector(".add-row button").addEventListener("click", () => addValue(editor, input));
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); addValue(editor, input); }
    });
  });
  $("level").addEventListener("change", (event) => { state.profile.experience_level = event.target.value; });
}

async function onUpdate() {
  if (state.busy || !state.profile) return;
  clearError();
  setBusy(true);
  try {
    await runSearch();
  } catch (err) {
    showError(err.message);
  } finally {
    hideStatus();
    setBusy(false);
  }
}

// ---------------------------------------------------------------- search and results
async function runSearch() {
  showStatus("Searching jobs…");
  const data = await postJson("/jobs/search", { profile: state.profile, top_k: 10 }, 120000);
  state.fit.clear();
  renderJobs(data);
}

function safeUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch (_) {
    return null;
  }
}

function renderJobs(data) {
  $("results-section").hidden = false;
  const roles = data.queries.map((q) => q.role).filter(Boolean);
  $("queries-note").textContent = roles.length ? `Searched for: ${roles.join(", ")}` : "";

  const list = $("jobs");
  list.replaceChildren();
  if (!data.jobs.length) {
    list.append(el("li", "muted", "No matching jobs were found. Try adding skills or roles."));
    return;
  }
  data.jobs.forEach((job, index) => list.append(jobCard(job, index + 1)));
}

function jobCard(job, rank) {
  const card = el("li", "job");

  const head = el("div", "job-head");
  head.append(el("span", "rank", `${rank}.`));
  const titleBox = el("div");
  titleBox.append(el("h3", null, job.title));
  titleBox.append(el("p", "job-meta", [job.company, job.location].filter(Boolean).join(" · ")));
  head.append(titleBox);
  card.append(head);

  const tags = el("div", "tags");
  if (job.remote_allowed) tags.append(el("span", "tag tag-remote", "Remote"));
  job.level_notes.forEach((note) => tags.append(el("span", "tag tag-note", note)));
  if (job.also_posted_as.length) tags.append(el("span", "tag", `Posted ${job.also_posted_as.length + 1} times`));
  if (tags.children.length) card.append(tags);

  card.append(el("p", "snippet", `“${job.snippet.text.trim()}”`));

  const actions = el("div", "actions");
  const link = safeUrl(job.url);
  if (link) {
    const a = el("a", null, "View posting");
    a.href = link;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    actions.append(a);
  }
  const fitButton = el("button", null, "What am I missing?");
  fitButton.type = "button";
  fitButton.setAttribute("aria-expanded", "false");
  actions.append(fitButton);
  card.append(actions);

  const panel = el("div", "fit");
  panel.hidden = true;
  card.append(panel);
  fitButton.addEventListener("click", () => toggleFit(job, fitButton, panel));

  return card;
}

// ---------------------------------------------------------------- fit analysis
async function toggleFit(job, button, panel) {
  if (button.getAttribute("aria-expanded") === "true") {
    button.setAttribute("aria-expanded", "false");
    panel.hidden = true;
    return;
  }
  button.setAttribute("aria-expanded", "true");
  panel.hidden = false;

  if (state.fit.has(job.job_id)) { renderFit(panel, state.fit.get(job.job_id)); return; }

  panel.replaceChildren(el("p", "loading", "Analysing this posting… (about 5 to 10 seconds)"));
  button.disabled = true;
  try {
    const fit = await postJson(`/jobs/${job.job_id}/fit`, { profile: state.profile }, 60000);
    state.fit.set(job.job_id, fit);
    renderFit(panel, fit);
  } catch (err) {
    panel.replaceChildren(el("p", "error-inline", err.message));
    button.setAttribute("aria-expanded", "false");   // clicking again retries
  } finally {
    button.disabled = false;
  }
}

function skillBox(title, items, kind) {
  const box = el("div", `skills skills-${kind}`);
  box.append(el("h4", null, title));
  if (!items.length) {
    box.append(el("p", "muted", "None found."));
    return box;
  }
  const list = el("ul");
  items.forEach((item) => list.append(el("li", null, item.skill)));
  box.append(list);
  return box;
}

function renderFit(panel, fit) {
  panel.replaceChildren();
  panel.append(el("p", "fit-summary", fit.summary));
  panel.append(skillBox("Skills you have that this posting asks for", fit.matched_skills, "match"));
  panel.append(skillBox("Skills this posting asks for that are not on your profile", fit.missing_skills, "miss"));

  const items = [...fit.matched_skills, ...fit.missing_skills];
  if (items.length) {
    const details = el("details", "evidence");
    details.append(el("summary", null, "Evidence from the posting"));
    items.forEach((item) => details.append(el("p", "quote", `${item.skill}: “${item.quote}”`)));
    fit.citations.forEach((c) => details.append(el("blockquote", null, c.text)));
    panel.append(details);
  }
}

// ---------------------------------------------------------------- start-up
function init() {
  $("upload-form").addEventListener("submit", onSubmit);
  $("update-btn").addEventListener("click", onUpdate);
  $("file").addEventListener("change", updateFileLabel);
  wireEditors();

  const zone = $("dropzone");
  ["dragenter", "dragover"].forEach((name) =>
    zone.addEventListener(name, (e) => { e.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((name) =>
    zone.addEventListener(name, (e) => { e.preventDefault(); zone.classList.remove("over"); }));
  zone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) {
      $("file").files = e.dataTransfer.files;
      updateFileLabel();
    }
  });
}

init();