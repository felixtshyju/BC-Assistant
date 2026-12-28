const state = {
  sse: null,
  status: "sleeping",
  micLevel: 0,
  ttsLevel: 0,
  micPaused: false,
  activeBcBubble: null,
  installedApps: [],
  orbPhase: 0,
  lastFrameAt: 0,
  aiReady: true,
};

const el = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function openLightbox(url) {
  if (!url) return;
  el("lightboxImg").src = url;
  el("imageLightbox").classList.remove("hidden");
}

function appendMessage(kind, text, imageUrl = null) {
  const feed = el("chatFeed");
  const div = document.createElement("div");
  div.className = `msg msg-${kind}`;
  div.textContent = text;
  if (imageUrl) {
    const img = document.createElement("img");
    img.src = imageUrl;
    img.className = "inline-preview";
    img.onclick = () => openLightbox(imageUrl);
    div.appendChild(img);
  }
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
  return div;
}

async function apiGet(url) {
  const res = await fetch(url);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

function sendCmd(type, payload = {}) {
  apiPost("/api/command", { type, ...payload }).catch(() => {});
}

function updateStateUI(status) {
  state.status = status;
  const labels = {
    sleeping: "Standby",
    listening: "Listening",
    thinking: "Thinking",
    speaking: "Speaking",
  };
  const pill = el("statePill");
  pill.className = `pill state-pill ${status}`;
  pill.textContent = labels[status] || status;

  el("orbStateText").textContent = labels[status] || status;
  el("orbSubText").textContent =
    status === "sleeping" ? 'Say "BC wake"' :
    status === "listening" ? "Listening..." :
    status === "thinking" ? "Working on it..." :
    status === "speaking" ? "Speaking..." : "";

  el("btnWakeToggle").textContent = status === "sleeping" ? "Wake BC" : "Sleep BC";
  drawOrbFrame(performance.now());
}

function updateMicButton(paused) {
  state.micPaused = !!paused;
  const btn = el("btnMicToggle");
  btn.classList.toggle("muted", state.micPaused);
  btn.title = state.micPaused ? "Microphone muted (click to unmute)" : "Mute microphone";
}

function updateTelemetry(t) {
  if (!t) return;
  el("gpuName").textContent = t.gpu_name || "GPU";
  el("gpuUtilText").textContent = t.gpu_util_percent != null ? `${Math.round(t.gpu_util_percent)}%` : "N/A";
  el("gpuMeter").style.width = `${Math.min(100, t.gpu_util_percent || 0)}%`;

  if (t.vram_used_mb != null && t.vram_total_mb) {
    const vramUsedGb = (Number(t.vram_used_mb) / 1024).toFixed(1);
    const vramTotGb = (Number(t.vram_total_mb) / 1024).toFixed(1);
    el("vramText").textContent = `${vramUsedGb} / ${vramTotGb} GB`;
    el("vramMeter").style.width = `${Math.min(100, (t.vram_used_mb / t.vram_total_mb) * 100)}%`;
  }
  el("cpuText").textContent = `${Math.round(t.cpu_percent || 0)}%`;
  el("cpuMeter").style.width = `${Math.min(100, t.cpu_percent || 0)}%`;

  if (t.ram_used_gb != null && t.ram_total_gb != null) {
    el("ramText").textContent = `${Number(t.ram_used_gb).toFixed(1)} / ${Number(t.ram_total_gb).toFixed(1)} GB`;
  }
  el("ramMeter").style.width = `${Math.min(100, Math.round(t.ram_percent || 0))}%`;

  el("tierReasonText").textContent = `${t.reason || ""}`;
  el("modelPill").textContent = t.active_model ? `Model: ${t.active_model}` : "Memory: Idle (0 VRAM)";
  if (t.storage) {
    el("storagePill").textContent = `Storage: ${Number(t.storage.used_gb || 0).toFixed(1)} / ${Math.round(t.storage.budget_gb || 50)} GB`;
  }
  if (t.mode_override) {
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === t.mode_override);
    });
  }
}

function handleServerEvent(msg) {
  if (msg.type === "init") {
    updateStateUI(msg.status || "sleeping");
    updateMicButton(msg.mic_paused);
    if (msg.telemetry) updateTelemetry(msg.telemetry);
    if (Array.isArray(msg.history) && msg.history.length > 0) {
      const feed = el("chatFeed");
      feed.innerHTML = "";
      msg.history.forEach((h) => appendMessage(h.kind, h.text, h.image_url || null));
    }
  } else if (msg.type === "state") {
    updateStateUI(msg.status);
  } else if (msg.type === "mic") {
    updateMicButton(msg.paused);
  } else if (msg.type === "levels") {
    state.micLevel = msg.mic || 0;
    state.ttsLevel = msg.tts || 0;
    el("micMeterFill").style.width = `${Math.min(100, Math.round(state.micLevel * 100))}%`;
    el("ttsMeterFill").style.width = `${Math.min(100, Math.round(state.ttsLevel * 100))}%`;
  } else if (msg.type === "telemetry") {
    updateTelemetry(msg.data);
  } else if (msg.type === "user_text") {
    state.activeBcBubble = null;
    appendMessage("user", msg.text);
  } else if (msg.type === "bc_delta") {
    if (!state.activeBcBubble) {
      state.activeBcBubble = appendMessage("bc", "");
    }
    state.activeBcBubble.textContent += msg.text;
    el("chatFeed").scrollTop = el("chatFeed").scrollHeight;
  } else if (msg.type === "bc_done") {
    if (!state.activeBcBubble && msg.text) {
      appendMessage("bc", msg.text, msg.image_url || null);
    } else if (state.activeBcBubble) {
      if (msg.text) state.activeBcBubble.textContent = msg.text;
      if (msg.image_url) {
        const img = document.createElement("img");
        img.src = msg.image_url;
        img.className = "inline-preview";
        img.onclick = () => openLightbox(msg.image_url);
        state.activeBcBubble.appendChild(img);
      }
    }
    state.activeBcBubble = null;
  } else if (msg.type === "action") {
    appendMessage("action", msg.text, msg.image_url || null);
    refreshThumbnails();
  } else if (msg.type === "system") {
    appendMessage("system", msg.text);
  } else if (msg.type === "refresh_views") {
    refreshAllTabs();
  }
}

function connectEvents() {
  if (state.sse) {
    state.sse.close();
  }
  const es = new EventSource("/events");
  state.sse = es;
  es.onmessage = (evt) => {
    try {
      handleServerEvent(JSON.parse(evt.data));
    } catch (_) {}
  };
  es.onerror = () => {
    es.close();
    setTimeout(connectEvents, 1800);
  };
}

function drawOrbFrame() {
  const canvas = el("voiceOrb");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const cx = w / 2;
  const cy = h / 2;

  ctx.clearRect(0, 0, w, h);

  const energy =
    state.status === "speaking" ? 0.25 + state.ttsLevel * 0.85 :
    state.status === "listening" ? 0.15 + state.micLevel * 0.8 :
    state.status === "thinking" ? 0.42 : 0.05;

  const color =
    state.status === "speaking" ? "245, 158, 11" :
    state.status === "thinking" ? "139, 92, 246" :
    state.status === "listening" ? "16, 185, 129" :
    state.status === "sleeping" ? "148, 163, 184" : "56, 189, 248";

  state.orbPhase += state.status === "thinking" ? 0.06 : 0.03;

  const grad = ctx.createRadialGradient(cx, cy, 10, cx, cy, 86);
  grad.addColorStop(0, `rgba(${color}, ${0.26 + energy * 0.28})`);
  grad.addColorStop(1, `rgba(${color}, 0)`);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, 86, 0, Math.PI * 2);
  ctx.fill();

  const points = 40;
  ctx.strokeStyle = `rgba(${color}, 0.84)`;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i <= points; i++) {
    const a = (i / points) * Math.PI * 2;
    const wave = Math.sin(a * 4 + state.orbPhase * 2.2) * energy * 10;
    const r = 52 + wave;
    const x = cx + Math.cos(a) * r;
    const y = cy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.stroke();

  ctx.strokeStyle = `rgba(${color}, 0.28)`;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(cx, cy, 70 + energy * 6, 0, Math.PI * 2);
  ctx.stroke();
}

function orbTick(ts) {
  if (!document.hidden && state.status !== "sleeping") {
    if (ts - state.lastFrameAt >= 42) {
      state.lastFrameAt = ts;
      drawOrbFrame();
    }
  }
  requestAnimationFrame(orbTick);
}

async function refreshThumbnails() {
  const data = await apiGet("/api/thumbnails");
  state.aiReady = !!data.ai_ready;
  const root = el("thumbGallery");
  root.innerHTML = "";
  (data.items || []).forEach((item) => {
    const card = document.createElement("div");
    card.className = "thumb-card";
    card.onclick = () => openLightbox(item.url);
    card.innerHTML = `<img src="${escapeHtml(item.url)}" alt="${escapeHtml(item.name)}" /><div>${escapeHtml(item.name)}</div>`;
    root.appendChild(card);
  });
  const btn = el("btnGenerateAI");
  if (!btn.disabled) {
    btn.textContent = state.aiReady ? "Generate AI Image" : "AI Image Engine Missing";
  }
}

async function refreshKnowledge() {
  const data = await apiGet("/api/knowledge");
  el("ragChunkCount").textContent = data.chunk_count || 0;
  const root = el("ragDocList");
  root.innerHTML = "";
  (data.docs || []).forEach((d) => {
    const item = document.createElement("div");
    item.className = "list-item";
    item.innerHTML = `<span>${escapeHtml(d.name)}</span><span>${d.size_kb} KB</span>`;
    root.appendChild(item);
  });
}

async function refreshWorkflowsAndApps() {
  const data = await apiGet("/api/workflows");
  const wfRoot = el("workflowList");
  wfRoot.innerHTML = "";
  Object.entries(data.workflows || {}).forEach(([name, wf]) => {
    const row = document.createElement("div");
    row.className = "list-item";
    row.innerHTML = `<div><strong>${escapeHtml(name)}</strong><div class="hint">${escapeHtml(wf.description || "")}</div></div>`;
    const btn = document.createElement("button");
    btn.className = "btn btn-primary";
    btn.textContent = "Run";
    btn.onclick = () => sendCmd("command", { text: `run workflow ${name}` });
    row.appendChild(btn);
    wfRoot.appendChild(row);
  });

  state.installedApps = data.apps || [];
  renderAppsList(el("appSearchInput").value || "");
}

function renderAppsList(filter) {
  const root = el("installedAppsList");
  root.innerHTML = "";
  const q = filter.trim().toLowerCase();
  state.installedApps
    .filter((a) => !q || a.toLowerCase().includes(q))
    .slice(0, 80)
    .forEach((app) => {
      const row = document.createElement("div");
      row.className = "list-item";
      const lbl = document.createElement("span");
      lbl.textContent = app;
      row.appendChild(lbl);

      const act = document.createElement("div");
      act.className = "row-actions";
      const openBtn = document.createElement("button");
      openBtn.className = "btn";
      openBtn.textContent = "Open";
      openBtn.onclick = () => sendCmd("command", { text: `open ${app}` });
      const closeBtn = document.createElement("button");
      closeBtn.className = "btn btn-soft-danger";
      closeBtn.textContent = "Close";
      closeBtn.onclick = () => sendCmd("command", { text: `close ${app}` });
      act.appendChild(openBtn);
      act.appendChild(closeBtn);
      row.appendChild(act);
      root.appendChild(row);
    });
}

async function refreshEngineInfo() {
  const data = await apiGet("/api/engine");
  const s = data.settings || {};
  if (s.tts) {
    el("setKokoroVoice").value = s.tts.kokoro_voice || "bm_george";
    el("setVoiceSpeed").value = s.tts.kokoro_speed || 1.05;
    el("lblVoiceSpeed").textContent = Number(el("setVoiceSpeed").value).toFixed(2);
  }
  if (s.audio) {
    el("setSilence").value = s.audio.silence_seconds_awake || 0.90;
    el("lblSilence").textContent = Number(el("setSilence").value).toFixed(2);
  }
  if (s.stt) {
    el("setWhisperModel").value = s.stt.whisper_model || "base";
    el("setSttLang").value = s.stt.language || "en";
  }
  if (s.engine && s.engine.preferred_primary) {
    el("setPrimaryModel").value = s.engine.preferred_primary;
  }

  const modelsHtml = (data.models || [])
    .map((m) => `<div>&bull; <strong>${escapeHtml(m.name)}</strong> (${m.size_gb} GB &middot; ${escapeHtml(m.kind)})</div>`)
    .join("");
  const stor = data.storage || {};
  el("engineModelsInfo").innerHTML = `
    <div><strong>Voice Output:</strong> ${escapeHtml(data.tts_backend || "Ready")}</div>
    <div><strong>Speech Input:</strong> ${escapeHtml(data.stt_backend || "Ready")}</div>
    <div><strong>AI Image Studio:</strong> ${data.image_ready ? "Z-Image-Turbo GPU Ready" : "Not Available"}</div>
    <div><strong>Disk Used:</strong> ${stor.used_gb || 0} GB / ${stor.budget_gb || 50} GB (${stor.remaining_gb || 0} GB free)</div>
    <hr class="sep" />
    <div><strong>Available Models:</strong></div>
    ${modelsHtml || "<div>No models found.</div>"}
  `;
}

function refreshAllTabs() {
  refreshThumbnails();
  refreshKnowledge();
  refreshWorkflowsAndApps();
  refreshEngineInfo();
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
    };
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.onclick = () => sendCmd("set_mode", { mode: btn.dataset.mode });
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.onclick = () => sendCmd("command", { text: btn.dataset.cmd });
  });

  el("btnWakeToggle").onclick = () => sendCmd(state.status === "sleeping" ? "wake" : "sleep");
  el("orbClickTarget").onclick = () => sendCmd(state.status === "sleeping" ? "wake" : "sleep");
  el("btnInterrupt").onclick = () => sendCmd("interrupt");
  el("btnSeeScreen").onclick = () => sendCmd("see_screen", { question: "Describe what is on my screen." });
  el("btnMicToggle").onclick = () => sendCmd("toggle_mic");

  el("btnCloseLightbox").onclick = () => el("imageLightbox").classList.add("hidden");
  el("imageLightbox").onclick = (e) => {
    if (e.target === el("imageLightbox")) el("imageLightbox").classList.add("hidden");
  };

  const sendChat = () => {
    const val = el("chatInput").value.trim();
    if (!val) return;
    el("chatInput").value = "";
    sendCmd("command", { text: val });
  };
  el("btnSend").onclick = sendChat;
  el("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendChat();
  });

  el("btnGenerateAI").onclick = async () => {
    const prompt = el("aiPrompt").value.trim();
    if (!prompt) {
      appendMessage("system", "Enter a prompt in Image & Thumbnail Studio first.");
      return;
    }
    const [w, h] = el("aiSize").value.split("x").map(Number);
    el("btnGenerateAI").disabled = true;
    el("btnGenerateAI").textContent = "Generating AI Image...";
    try {
      const res = await apiPost("/api/ai_image", {
        prompt,
        style: el("aiStyle").value,
        width: w,
        height: h,
        overlay_title: el("aiOverlayTitle").value.trim(),
        overlay_badge: el("aiOverlayBadge").value.trim(),
      });
      appendMessage(res.ok ? "action" : "system", res.message, res.image_url || null);
    } finally {
      el("btnGenerateAI").disabled = false;
      refreshThumbnails();
    }
  };

  el("btnMakeThumb").onclick = async () => {
    const res = await apiPost("/api/thumbnails", {
      title: el("thumbTitle").value.trim() || "LIVE STREAM",
      subtitle: el("thumbSub").value.trim(),
      badge: el("thumbBadge").value.trim() || "LIVE",
      theme: el("thumbTheme").value,
    });
    appendMessage(res.ok ? "action" : "system", res.message, res.image_url || null);
    refreshThumbnails();
  };

  el("btnRefreshGallery").onclick = refreshThumbnails;

  el("btnSaveKnowledge").onclick = async () => {
    const content = el("ragContent").value;
    if (!content.trim()) return;
    await apiPost("/api/knowledge", {
      filename: el("ragFilename").value.trim() || "note.md",
      content,
    });
    el("ragContent").value = "";
    refreshKnowledge();
  };
  el("btnRebuildKnowledge").onclick = async () => {
    await apiPost("/api/knowledge/rebuild", {});
    refreshKnowledge();
  };

  el("btnSaveWorkflow").onclick = async () => {
    const name = el("wfName").value.trim();
    if (!name) return;
    await apiPost("/api/workflows", {
      name,
      apps: el("wfApps").value.split(",").map((s) => s.trim()).filter(Boolean),
      urls: el("wfUrls").value.split(",").map((s) => s.trim()).filter(Boolean),
      eco_mode: el("wfEco").checked,
    });
    el("wfName").value = "";
    el("wfApps").value = "";
    el("wfUrls").value = "";
    refreshWorkflowsAndApps();
  };

  el("appSearchInput").addEventListener("input", (e) => renderAppsList(e.target.value));

  el("setVoiceSpeed").oninput = () => { el("lblVoiceSpeed").textContent = Number(el("setVoiceSpeed").value).toFixed(2); };
  el("setSilence").oninput = () => { el("lblSilence").textContent = Number(el("setSilence").value).toFixed(2); };

  el("btnApplySettings").onclick = async () => {
    await apiPost("/api/settings", {
      kokoro_voice: el("setKokoroVoice").value,
      kokoro_speed: parseFloat(el("setVoiceSpeed").value),
      silence_seconds_awake: parseFloat(el("setSilence").value),
      whisper_model: el("setWhisperModel").value,
      stt_language: el("setSttLang").value,
      preferred_primary: el("setPrimaryModel").value,
    });
    appendMessage("system", "Preferences saved.");
    refreshEngineInfo();
  };

  el("btnTestVoice").onclick = () => sendCmd("test_voice");
  el("btnDesktopShortcut").onclick = async () => {
    const res = await apiPost("/api/shortcut", {});
    appendMessage("system", res.ok ? `Desktop shortcut created: ${res.path}` : (res.message || "Could not create shortcut."));
  };
}

window.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  connectEvents();
  refreshAllTabs();
  drawOrbFrame();
  requestAnimationFrame(orbTick);
});
