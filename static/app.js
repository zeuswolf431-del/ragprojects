const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const uploadStatus = document.getElementById("uploadStatus");
const chatWindow = document.getElementById("chatWindow");
const askForm = document.getElementById("askForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

let isProcessing = false;

// ---------- Upload helpers ----------
browseBtn.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("click", (e) => {
  if (e.target === dropZone || e.target.tagName === "P") fileInput.click();
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

async function handleFile(file) {
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    setStatus("Only PDF files are allowed.", "error");
    return;
  }

  setStatus("Uploading & processing PDF… this may take a moment.", "");
  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();

    if (!data.success) {
      setStatus(data.error || "Upload failed", "error");
      return;
    }

    setStatus(
      `✓ Loaded “${data.filename}” · ${data.pages} pages · ${data.chunks} chunks`,
      "success"
    );
    questionInput.disabled = false;
    askBtn.disabled = false;
    questionInput.focus();

    addMessage(
      `PDF ready! You can now ask questions about “${data.filename}”.`,
      "bot"
    );
  } catch (err) {
    setStatus("Network or server error: " + err.message, "error");
  }
}

function setStatus(msg, type) {
  uploadStatus.textContent = msg;
  uploadStatus.className = "status " + (type || "");
}

// ---------- Chat ----------
askForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = questionInput.value.trim();
  if (!q || isProcessing) return;

  isProcessing = true;
  askBtn.disabled = true;
  questionInput.value = "";
  addMessage(q, "user");

  const thinking = addMessage("", "bot", true);

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    const data = await res.json();

    thinking.remove();

    if (!data.success) {
      addMessage(data.error || "Something went wrong.", "bot");
    } else {
      let html = escapeHtml(data.answer);
      if (data.sources && data.sources.length) {
        html += `<div class="sources"><details><summary>Sources (${data.sources.length})</summary>`;
        data.sources.forEach((s) => {
          html += `<div>• Page ${s.page} (score ${s.score}) — ${escapeHtml(s.preview)}</div>`;
        });
        html += `</details></div>`;
      }
      addMessage(html, "bot", false, true);
    }
  } catch (err) {
    thinking.remove();
    addMessage("Request failed: " + err.message, "bot");
  } finally {
    isProcessing = false;
    askBtn.disabled = false;
    questionInput.focus();
  }
});

function addMessage(content, role, isTyping = false, isHtml = false) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  if (isTyping) {
    div.innerHTML = `<span class="typing"><span></span><span></span><span></span></span>`;
  } else if (isHtml) {
    div.innerHTML = content;
  } else {
    div.textContent = content;
  }
  chatWindow.appendChild(div);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return div;
}

function escapeHtml(text) {
  const d = document.createElement("div");
  d.textContent = text;
  return d.innerHTML;
}
