// ============================================
// STATE
// ============================================
let selectedPapers = new Set(); // empty set = search all papers

// ============================================
// ELEMENTS
// ============================================
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadProgress = document.getElementById("upload-progress");
const paperList = document.getElementById("paper-list");
const libraryEmpty = document.getElementById("library-empty");

const askForm = document.getElementById("ask-form");
const questionInput = document.getElementById("question-input");
const askButton = document.getElementById("ask-button");
const conversation = document.getElementById("conversation");
const scopeHint = document.getElementById("scope-hint");

const qaTemplate = document.getElementById("qa-template");
const chipTemplate = document.getElementById("source-chip-template");

// ============================================
// LIBRARY: load papers on page load
// ============================================
async function loadPapers() {
  try {
    const res = await fetch("/api/papers");
    const data = await res.json();
    renderPaperList(data.papers || []);
  } catch (err) {
    console.error("Failed to load papers:", err);
  }
}

function renderPaperList(papers) {
  paperList.innerHTML = "";

  if (papers.length === 0) {
    libraryEmpty.style.display = "block";
    return;
  }
  libraryEmpty.style.display = "none";

  papers.forEach((paper, i) => {
    const li = document.createElement("li");
    li.className = "paper-item";
    li.style.animationDelay = `${i * 0.03}s`;

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = selectedPapers.size === 0 || selectedPapers.has(paper);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        selectedPapers.add(paper);
      } else {
        selectedPapers.delete(paper);
      }
      if (selectedPapers.size === papers.length) {
        selectedPapers.clear();
      }
      updateScopeHint(papers.length);
    });

    const name = document.createElement("span");
    name.className = "paper-name";
    name.textContent = paper;
    name.title = paper;

    const removeBtn = document.createElement("button");
    removeBtn.className = "remove-btn";
    removeBtn.textContent = "✕";
    removeBtn.title = "Remove this paper";
    removeBtn.addEventListener("click", async () => {
      li.style.transition = "opacity 0.2s ease";
      li.style.opacity = "0";
      await fetch(`/api/papers/${encodeURIComponent(paper)}`, { method: "DELETE" });
      selectedPapers.delete(paper);
      loadPapers();
    });

    li.appendChild(checkbox);
    li.appendChild(name);
    li.appendChild(removeBtn);
    paperList.appendChild(li);
  });

  updateScopeHint(papers.length);
}

function updateScopeHint(totalPapers) {
  if (selectedPapers.size === 0) {
    scopeHint.textContent = totalPapers > 0
      ? `Searching across all ${totalPapers} uploaded paper${totalPapers > 1 ? "s" : ""}.`
      : "Upload a paper to get started.";
  } else {
    scopeHint.textContent = `Searching only: ${[...selectedPapers].join(", ")}`;
  }
}

// ============================================
// UPLOAD — one file at a time, so progress is real
// ============================================
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    uploadFilesSequentially(fileInput.files);
  }
});

["dragover", "dragenter"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});

dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files.length > 0) uploadFilesSequentially(files);
});

async function uploadFilesSequentially(fileListRaw) {
  const files = Array.from(fileListRaw);
  const rows = {};

  // Create a pending row per file up front, so the user sees the full queue
  files.forEach((f) => {
    const row = document.createElement("div");
    row.className = "upload-item pending";
    row.innerHTML = `
      <span class="u-name">${f.name}</span>
      <span class="u-status"><span class="spinner"></span>Queued</span>
    `;
    uploadProgress.appendChild(row);
    rows[f.name] = row;
  });

  // Upload + ingest ONE file at a time so each shows real, individual progress
  // instead of the whole batch appearing stuck until everything finishes.
  for (const file of files) {
    const row = rows[file.name];
    row.querySelector(".u-status").innerHTML = `<span class="spinner"></span>Processing`;

    const formData = new FormData();
    formData.append("files", file);

    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      const result = (data.results || [])[0];

      row.classList.remove("pending");
      if (result && result.status === "success") {
        row.classList.add("success");
        row.querySelector(".u-status").textContent = "Done";
      } else {
        row.classList.add("error");
        row.querySelector(".u-status").textContent = (result && result.message) || "Failed";
      }
    } catch (err) {
      row.classList.remove("pending");
      row.classList.add("error");
      row.querySelector(".u-status").textContent = "Failed";
    }

    loadPapers(); // refresh library after each file so it's not a long silent wait
  }

  // Clear finished rows after a short delay to keep the sidebar tidy
  setTimeout(() => { uploadProgress.innerHTML = ""; }, 4000);

  fileInput.value = "";
}

// ============================================
// ASK — with staged "thinking" status
// ============================================
const THINKING_STAGES = [
  "Searching your library…",
  "Reading the relevant pages…",
  "Cross-checking sources…",
  "Drafting a detailed answer…"
];

askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  askButton.disabled = true;
  askButton.innerHTML = `<span class="btn-spinner"></span>Thinking`;

  const qaNode = qaTemplate.content.cloneNode(true);
  const qaPair = qaNode.querySelector(".qa-pair");
  qaNode.querySelector(".question-text").textContent = question;
  const answerText = qaNode.querySelector(".answer-text");
  answerText.classList.add("loading");
  answerText.textContent = THINKING_STAGES[0];

  conversation.prepend(qaPair);
  questionInput.value = "";

  // Cycle through staged status messages while the real request is in flight.
  // This is genuinely useful feedback (retrieval + generation does take a
  // few seconds locally) rather than a static frozen spinner.
  let stageIndex = 0;
  const stageInterval = setInterval(() => {
    stageIndex = (stageIndex + 1) % THINKING_STAGES.length;
    answerText.textContent = THINKING_STAGES[stageIndex];
  }, 1400);

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        papers: selectedPapers.size > 0 ? [...selectedPapers] : []
      })
    });
    const data = await res.json();

    clearInterval(stageInterval);
    answerText.classList.remove("loading");

    if (data.error) {
      answerText.textContent = `Something went wrong: ${data.error}`;
    } else {
      answerText.textContent = data.answer;
      renderSources(qaPair.querySelector(".sources"), data.sources || []);

      if (data.query_type && data.query_type !== "text") {
        const badge = qaPair.querySelector(".type-badge");
        badge.textContent = data.query_type;
        badge.classList.add(data.query_type);
        badge.style.display = "inline-block";
      }

      if (data.warning) {
        const warningEl = qaPair.querySelector(".validation-warning");
        warningEl.textContent = `⚠ ${data.warning}`;
        warningEl.style.display = "block";
      }
    }
  } catch (err) {
    clearInterval(stageInterval);
    answerText.classList.remove("loading");
    answerText.textContent = "Couldn't reach the server. Is app.py running?";
  }

  askButton.disabled = false;
  askButton.textContent = "Ask";
});

function renderSources(container, sources) {
  sources.forEach((source, i) => {
    const chipNode = chipTemplate.content.cloneNode(true);
    const chip = chipNode.querySelector(".source-chip");
    chip.style.animationDelay = `${i * 0.05}s`;
    chipNode.querySelector(".chip-paper").textContent = source.paper;
    chipNode.querySelector(".chip-page").textContent = `p.${source.page}`;

    chip.addEventListener("click", () => toggleExcerpt(chip, source));

    container.appendChild(chipNode);
  });
}

function toggleExcerpt(chip, source) {
  const existing = chip.nextElementSibling;
  if (existing && existing.classList.contains("excerpt-card")) {
    existing.remove();
    return;
  }

  const card = document.createElement("div");
  card.className = "excerpt-card";
  card.style.cssText = `
    flex-basis: 100%;
    font-family: var(--font-mono);
    font-size: 12px;
    line-height: 1.6;
    color: var(--text-soft);
    background: var(--bg-elevated-2);
    border-left: 2px solid var(--brass);
    padding: 10px 14px;
    margin-top: 4px;
    border-radius: 0 6px 6px 0;
  `;
  card.textContent = source.excerpt || "No excerpt available.";
  chip.insertAdjacentElement("afterend", card);
}

// ============================================
// INIT
// ============================================
loadPapers();
