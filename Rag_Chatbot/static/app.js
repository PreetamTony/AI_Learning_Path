const statusEl = document.querySelector("#status");
const docsEl = document.querySelector("#documents");
const messagesEl = document.querySelector("#messages");
const chatForm = document.querySelector("#chatForm");
const uploadForm = document.querySelector("#uploadForm");
const textForm = document.querySelector("#textForm");
const clearBtn = document.querySelector("#clearBtn");
const questionInput = document.querySelector("#questionInput");
const sendBtn = document.querySelector("#sendBtn");

const history = [];

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed");
  return payload;
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  })[char]);
}

async function refreshStatus() {
  const status = await api("/api/status");
  statusEl.textContent = `${status.chunks} chunks indexed · ${status.model}`;
  docsEl.innerHTML = "";
  if (!status.documents.length) {
    docsEl.innerHTML = "<li>No sources indexed yet.</li>";
    return;
  }
  for (const doc of status.documents) {
    const li = document.createElement("li");
    li.textContent = doc;
    docsEl.appendChild(li);
  }
}

function addMessage(role, content, sources = []) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = role === "user" ? "You" : "AI";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = escapeHtml(content);

  if (sources.length) {
    const sourceWrap = document.createElement("div");
    sourceWrap.className = "sources";
    sourceWrap.innerHTML = sources.map((source, index) => `
      <div class="source">
        <strong>Source ${index + 1}: ${escapeHtml(source.source)} · chunk ${source.chunk_index}</strong><br />
        ${escapeHtml(source.snippet)}
      </div>
    `).join("");
    bubble.appendChild(sourceWrap);
  }

  article.appendChild(avatar);
  article.appendChild(bubble);
  messagesEl.appendChild(article);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setBusy(isBusy) {
  sendBtn.disabled = isBusy;
  sendBtn.textContent = isBusy ? "Thinking" : "Send";
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;
  questionInput.value = "";
  addMessage("user", question);
  history.push({ role: "user", content: question });
  setBusy(true);

  try {
    const result = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history }),
    });
    addMessage("assistant", result.answer, result.sources || []);
    history.push({ role: "assistant", content: result.answer });
  } catch (error) {
    addMessage("assistant", error.message);
  } finally {
    setBusy(false);
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.querySelector("#fileInput");
  if (!input.files.length) return;
  const data = new FormData();
  data.append("file", input.files[0]);
  const button = uploadForm.querySelector("button");
  button.disabled = true;
  button.textContent = "Indexing";
  try {
    const result = await api("/api/upload", { method: "POST", body: data });
    addMessage("assistant", `Indexed ${result.chunks_added} chunks from ${result.filename}.`);
    input.value = "";
    await refreshStatus();
  } catch (error) {
    addMessage("assistant", error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Upload document";
  }
});

textForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const title = document.querySelector("#titleInput").value.trim();
  const text = document.querySelector("#textInput").value.trim();
  if (!text) return;
  const button = textForm.querySelector("button");
  button.disabled = true;
  button.textContent = "Indexing";
  try {
    const result = await api("/api/ingest-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, text }),
    });
    addMessage("assistant", `Indexed ${result.chunks_added} chunks from ${title || "pasted knowledge"}.`);
    document.querySelector("#textInput").value = "";
    await refreshStatus();
  } catch (error) {
    addMessage("assistant", error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Add pasted knowledge";
  }
});

clearBtn.addEventListener("click", async () => {
  if (!confirm("Clear all indexed knowledge?")) return;
  await api("/api/clear", { method: "POST" });
  addMessage("assistant", "Knowledge base cleared.");
  await refreshStatus();
});

questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${questionInput.scrollHeight}px`;
});

refreshStatus().catch((error) => {
  statusEl.textContent = error.message;
});
