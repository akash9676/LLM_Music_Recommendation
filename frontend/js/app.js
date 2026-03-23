const api = (path, opts = {}) =>
  fetch(path, {
    credentials: "include",
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });

function setStatus(msg) {
  const el = document.getElementById("status-msg");
  if (el) el.textContent = msg || "";
}

async function checkAuth() {
  const label = document.getElementById("auth-label");
  try {
    const r = await api("/auth/status");
    const d = await r.json();
    if (d.authenticated) {
      label.textContent = "Connected";
      label.classList.add("ok");
    } else {
      label.textContent = "Not connected";
      label.classList.remove("ok");
    }
  } catch {
    label.textContent = "Error";
  }
}

let currentMode = "shuffle";

async function postMode(mode) {
  await api(`/recommend/session/mode?mode=${encodeURIComponent(mode)}`, { method: "POST" });
}

document.querySelectorAll(".mode-toggle .toggle").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".mode-toggle .toggle").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
    await postMode(currentMode);
  });
});

async function refreshPlayback() {
  try {
    const r = await api("/playback/state");
    const d = await r.json();
    const title = document.getElementById("np-title");
    const artist = document.getElementById("np-artist");
    const img = document.getElementById("np-image");
    const bar = document.getElementById("np-progress");
    if (d.item) {
      title.textContent = d.item.name || "—";
      artist.textContent = d.item.artist || "—";
      if (d.item.image) {
        img.style.backgroundImage = `url(${d.item.image})`;
      } else {
        img.style.backgroundImage = "";
      }
      const dur = d.item.duration_ms || 1;
      const p = d.progress_ms || 0;
      bar.style.width = `${Math.min(100, (p / dur) * 100)}%`;
    } else {
      title.textContent = "Nothing playing";
      artist.textContent = "Open Spotify on a device";
      img.style.backgroundImage = "";
      bar.style.width = "0%";
    }
  } catch {
    setStatus("Could not read playback state");
  }
}

function renderQueue(tracks) {
  const ul = document.getElementById("queue-list");
  ul.innerHTML = "";
  tracks.forEach((t) => {
    const li = document.createElement("li");
    li.innerHTML = `
      <div>
        <strong>${escapeHtml(t.name)}</strong>
        <div class="muted small">${escapeHtml(t.artist || "")}</div>
      </div>
      <div style="display:flex;align-items:center;gap:0.35rem;">
        <span class="small muted">${((t.confidence || 0) * 100).toFixed(0)}%</span>
        ${t.is_discovery ? '<span class="badge discovery">Discovery</span>' : ""}
        <button type="button" class="btn ghost small play-one" data-id="${escapeHtml(t.spotify_id)}">Play</button>
      </div>
    `;
    ul.appendChild(li);
  });
  ul.querySelectorAll(".play-one").forEach((b) => {
    b.addEventListener("click", () => playTrack(b.dataset.id));
  });
}

function escapeHtml(s) {
  if (!s) return "";
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
}

async function playTrack(spotifyId) {
  setStatus("");
  const r = await api("/playback/play", {
    method: "POST",
    body: JSON.stringify({ spotify_id: spotifyId }),
  });
  if (!r.ok) {
    const t = await r.text();
    try {
      const j = JSON.parse(t);
      setStatus(j.detail ? String(j.detail) : "Play failed: " + t);
    } catch {
      setStatus("Play failed: " + t);
    }
    return;
  }
  await refreshPlayback();
}

async function getRecommendations() {
  setStatus("Loading…");
  const path =
    currentMode === "smart_shuffle"
      ? "/recommend/smart-shuffle?count=9"
      : "/recommend/shuffle?count=10";
  const r = await api(path);
  const d = await r.json();
  if (d.detail) setStatus(d.detail);
  else setStatus("");
  renderQueue(d.tracks || []);
}

document.getElementById("btn-status").addEventListener("click", checkAuth);
document.getElementById("btn-sync").addEventListener("click", async () => {
  setStatus("Syncing…");
  const r = await api("/data/sync", { method: "POST" });
  const d = await r.json();
  setStatus(d.ok ? `Synced: ${d.num_liked} liked, ${d.num_items} items` : JSON.stringify(d));
});
document.getElementById("btn-train").addEventListener("click", async () => {
  setStatus("Training (may take a minute)…");
  const r = await api("/model/train", { method: "POST" });
  const d = await r.json();
  if (d.ok) {
    const parts = [
      `Trained on your library: ${d.num_liked ?? "?"} liked, ${d.num_recent ?? "?"} recent → ${d.num_items ?? "?"} unique items.`,
      d.checkpoint ? `Checkpoint: ${d.checkpoint}` : "",
    ].filter(Boolean);
    setStatus(parts.join(" "));
  } else {
    setStatus(JSON.stringify(d));
  }
});
document.getElementById("btn-eval").addEventListener("click", async () => {
  const r = await api("/model/evaluate", { method: "POST" });
  const d = await r.json();
  document.getElementById("metrics-panel").hidden = false;
  document.getElementById("metrics-pre").textContent = JSON.stringify(d, null, 2);
});
document.getElementById("btn-recs").addEventListener("click", getRecommendations);
document.getElementById("btn-reset-session").addEventListener("click", async () => {
  await api("/recommend/session/reset", { method: "POST" });
  document.getElementById("queue-list").innerHTML = "";
  setStatus("Session reset");
});

document.getElementById("btn-play").addEventListener("click", async () => {
  await api("/playback/play", { method: "POST", body: "{}" });
  await refreshPlayback();
});
document.getElementById("btn-pause").addEventListener("click", async () => {
  await api("/playback/pause", { method: "POST" });
  await refreshPlayback();
});
document.getElementById("btn-next").addEventListener("click", async () => {
  await api("/playback/next", { method: "POST" });
  await refreshPlayback();
});
document.getElementById("btn-prev").addEventListener("click", async () => {
  await api("/playback/previous", { method: "POST" });
  await refreshPlayback();
});

checkAuth();
refreshPlayback();
setInterval(refreshPlayback, 8000);
