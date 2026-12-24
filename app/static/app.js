/* VidMind - the whole front end. No build step, no framework, no CDN. */

const $ = (id) => document.getElementById(id);

const state = {
  video: null,
  transcript: [],
  poll: null,
  busy: false,
  settings: null,
  lastTime: 0,
};

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */
function escapeHtml(text) {
  return String(text == null ? "" : text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTime(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h) return h + ":" + String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  return m + ":" + String(s).padStart(2, "0");
}

function parseTime(text) {
  const parts = String(text).split(":").map(Number);
  if (parts.some(Number.isNaN)) return 0;
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  return parts[0] || 0;
}

function toast(message, ms) {
  const el = $("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { el.hidden = true; }, ms || 4200);
}

async function api(path, options) {
  const response = await fetch(path, Object.assign({ headers: { "Content-Type": "application/json" } }, options));
  let data = null;
  try { data = await response.json(); } catch (error) { data = null; }
  if (!response.ok) {
    const detail = (data && data.detail) || response.statusText || "Request failed";
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

/* Turn every timestamp inside a block of text into a clickable button. */
function linkTimestamps(html) {
  // "[4:12]" -> "4:12" so the brackets do not survive around the button
  html = html.replace(/\[(\d{1,2}:\d{2}(?::\d{2})?)\]/g, "$1");
  return html.replace(/(^|[\s(\[])(\d{1,2}:\d{2}(?::\d{2})?)(?=$|[\s)\].,;:!?])/g, (match, before, stamp) => {
    return before + '<button class="ts" type="button" data-t="' + parseTime(stamp) + '">' + stamp + "</button>";
  });
}

/* A small markdown renderer: headings, bullets, bold, paragraphs. */
function renderMarkdown(text) {
  const lines = String(text || "").replace(/\r/g, "").split("\n");
  const out = [];
  let listOpen = false;
  let paragraph = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      out.push("<p>" + inline(paragraph.join(" ")) + "</p>");
      paragraph = [];
    }
  };
  const closeList = () => {
    if (listOpen) { out.push("</ul>"); listOpen = false; }
  };
  const inline = (value) => {
    let html = escapeHtml(value);
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    return linkTimestamps(html);
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) { flushParagraph(); closeList(); continue; }
    if (/^#{1,6}\s+/.test(line)) {
      flushParagraph(); closeList();
      out.push("<h2>" + inline(line.replace(/^#{1,6}\s+/, "")) + "</h2>");
      continue;
    }
    if (/^[-*•]\s+/.test(line)) {
      flushParagraph();
      if (!listOpen) { out.push("<ul>"); listOpen = true; }
      out.push("<li>" + inline(line.replace(/^[-*•]\s+/, "")) + "</li>");
      continue;
    }
    closeList();
    paragraph.push(line);
  }
  flushParagraph();
  closeList();
  return out.join("");
}

/* ------------------------------------------------------------------ */
/* player                                                              */
/* ------------------------------------------------------------------ */

/* The iframe API script finishes loading before YT.Player exists; the API
   announces itself through window.onYouTubeIframeAPIReady.  Waiting for the
   script's "load" event alone throws "YT.Player is not a constructor". */
let youTubeApiPromise = null;
function loadYouTubeApi() {
  if (window.YT && window.YT.Player) return Promise.resolve();
  if (youTubeApiPromise) return youTubeApiPromise;
  youTubeApiPromise = new Promise((resolve, reject) => {
    const previous = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => {
      if (typeof previous === "function") previous();
      resolve();
    };
    const script = document.createElement("script");
    script.id = "yt-api";
    script.src = "https://www.youtube.com/iframe_api";
    script.addEventListener("error", () => { youTubeApiPromise = null; script.remove(); reject(new Error("blocked")); });
    document.head.appendChild(script);
  });
  return youTubeApiPromise;
}

const Player = {
  kind: null,
  yt: null,
  video: null,
  container: null,
  timer: null,
  ready: false,
  pendingSeek: null,

  load(info) {
    this.reset();
    const host = $("player");
    const placeholder = $("player-placeholder");
    host.innerHTML = "";
    placeholder.hidden = true;

    if (!info || info.kind === "none") {
      placeholder.hidden = false;
      return;
    }
    if (info.kind === "youtube") {
      this.kind = "youtube";
      this.mountYouTube(host, info.video_id);
      return;
    }
    if (info.kind === "facebook") {
      this.kind = "facebook";
      const iframe = document.createElement("iframe");
      iframe.src = "https://www.facebook.com/plugins/video.php?show_text=false&width=734&href=" +
        encodeURIComponent(info.url || "");
      iframe.setAttribute("allowfullscreen", "true");
      iframe.setAttribute("allow", "autoplay; encrypted-media; picture-in-picture");
      iframe.referrerPolicy = "strict-origin-when-cross-origin";
      host.appendChild(iframe);
      this.frame = iframe;
      this.ready = true;
      return;
    }
    if (info.kind === "html5") {
      this.kind = "html5";
      const video = document.createElement("video");
      video.src = info.src;
      if (info.poster) video.poster = info.poster;
      video.controls = true;
      video.preload = "metadata";
      video.playsInline = true;
      host.appendChild(video);
      this.video = video;
      this.ready = true;
      this.startClock();
      return;
    }
  },

  mountYouTube(host, videoId) {
    const target = document.createElement("div");
    target.id = "yt-target";
    host.appendChild(target);

    const build = () => {
      if (!document.getElementById("yt-target")) return; // another video was opened meanwhile
      this.yt = new window.YT.Player("yt-target", {
        videoId: videoId,
        playerVars: { rel: 0, modestbranding: 1, playsinline: 1 },
        events: {
          onReady: () => {
            this.ready = true;
            this.startClock();
            if (this.pendingSeek != null) { this.seek(this.pendingSeek); this.pendingSeek = null; }
          },
        },
      });
    };

    loadYouTubeApi().then(build).catch(() => {
      this.kind = "youtube-blocked";
      toast("The YouTube player could not be loaded. Timestamps still work in the transcript.", 6000);
    });
  },

  startClock() {
    clearInterval(this.timer);
    this.timer = setInterval(() => {
      const now = this.currentTime();
      if (now !== null) { state.lastTime = now; highlightAt(now); }
    }, 700);
  },

  currentTime() {
    try {
      if (this.kind === "html5" && this.video) return this.video.currentTime;
      if (this.kind === "youtube" && this.yt && this.yt.getCurrentTime) return this.yt.getCurrentTime();
    } catch (error) { /* player not ready */ }
    return null;
  },

  seek(seconds) {
    const t = Math.max(0, Number(seconds) || 0);
    if (this.kind === "html5" && this.video) {
      this.video.currentTime = t;
      this.video.play().catch(() => {});
      this.video.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return;
    }
    if (this.kind === "youtube") {
      if (this.yt && this.yt.seekTo) {
        this.yt.seekTo(t, true);
        if (this.yt.playVideo) this.yt.playVideo();
      } else {
        this.pendingSeek = t;
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    if (this.kind === "facebook") {
      const base = "https://www.facebook.com/plugins/video.php?show_text=false&width=734&t=" + Math.round(t) +
        "&href=" + encodeURIComponent((state.video && state.video.url) || "");
      this.frame.src = base;
      window.scrollTo({ top: 0, behavior: "smooth" });
      toast("Facebook's player cannot be seeked from outside. Reloaded at " + fmtTime(t) + ".", 5000);
      return;
    }
    toast("There is no player for this video, but the moment is " + fmtTime(t) + ".");
  },

  reset() {
    clearInterval(this.timer);
    this.timer = null;
    this.kind = null;
    this.yt = null;
    this.video = null;
    this.frame = null;
    this.ready = false;
    this.pendingSeek = null;
    const host = $("player");
    if (host) host.innerHTML = "";
  },
};

/* Highlight the mind-map node and transcript line closest to the playhead. */
let currentSecond = -1;
function highlightAt(seconds) {
  const rounded = Math.floor(seconds);
  if (rounded === currentSecond) return;
  currentSecond = rounded;
  document.querySelectorAll(".mm-node.is-current").forEach((el) => el.classList.remove("is-current"));
  const nodes = document.querySelectorAll(".mm-node[data-start]");
  let best = null;
  for (const node of nodes) {
    const start = Number(node.dataset.start);
    if (start <= rounded && (!best || start > Number(best.dataset.start))) best = node;
  }
  if (best) best.classList.add("is-current");
}

/* ------------------------------------------------------------------ */
/* rendering                                                           */
/* ------------------------------------------------------------------ */
function renderMindmap(map) {
  const host = $("mindmap");
  host.innerHTML = "";
  if (!map || !map.children || !map.children.length) {
    host.innerHTML = '<p class="muted small">No mind map yet.</p>';
    return;
  }

  const root = document.createElement("div");
  root.className = "mm-root";
  root.innerHTML = escapeHtml(map.title || "Video") +
    ' <button class="ts" type="button" data-t="0">0:00</button>';
  host.appendChild(root);

  const list = document.createElement("ul");
  list.className = "mm-list";

  const buildNode = (node, depth) => {
    const li = document.createElement("li");
    li.className = "mm-node";
    li.dataset.depth = String(depth);
    li.dataset.start = String(node.timestamp || 0);

    const row = document.createElement("div");
    row.className = "mm-row";

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "mm-toggle" + (node.children && node.children.length ? "" : " empty");
    toggle.textContent = "\u25BC";
    toggle.setAttribute("aria-label", "Fold");

    const title = document.createElement("span");
    title.className = "mm-title";
    title.textContent = node.title;

    const stamp = document.createElement("button");
    stamp.type = "button";
    stamp.className = "ts";
    stamp.dataset.t = String(node.timestamp || 0);
    stamp.textContent = fmtTime(node.timestamp || 0);

    row.appendChild(toggle);
    row.appendChild(title);
    row.appendChild(stamp);
    li.appendChild(row);

    if (node.children && node.children.length) {
      const childList = document.createElement("ul");
      childList.className = "mm-list mm-children";
      for (const child of node.children) childList.appendChild(buildNode(child, depth + 1));
      li.appendChild(childList);
      toggle.addEventListener("click", () => {
        childList.hidden = !childList.hidden;
        toggle.classList.toggle("collapsed", childList.hidden);
      });
    }
    return li;
  };

  for (const node of map.children) list.appendChild(buildNode(node, 1));
  host.appendChild(list);
}

function renderSummary(markdown, chapters) {
  const host = $("summary");
  // The uploader's own chapters come first: they are the outline the video
  // was made with, and each one jumps the player to its start.
  let head = "";
  if (Array.isArray(chapters) && chapters.length) {
    head = '<h3>Chapters</h3><ol class="chapters">' + chapters.map((c) =>
      '<li><button class="ts" type="button" data-t="' + Math.floor(Number(c.start) || 0) + '">' +
      fmtTime(c.start) + "</button> " + escapeHtml(String(c.title || "")) + "</li>").join("") + "</ol>";
  }
  if (!markdown) {
    host.innerHTML = head + '<p class="muted small">No summary yet.</p>';
    return;
  }
  host.innerHTML = head + renderMarkdown(markdown);
}

function renderTranscript(segments, filter) {
  const host = $("transcript");
  const needle = (filter || "").trim().toLowerCase();
  host.innerHTML = "";
  const fragment = document.createDocumentFragment();
  let shown = 0;

  for (const segment of segments) {
    const text = segment.text || "";
    const matches = !needle || text.toLowerCase().includes(needle);
    if (!matches) continue;
    shown += 1;

    const line = document.createElement("div");
    line.className = "t-line";
    line.dataset.start = String(segment.start || 0);

    const stamp = document.createElement("button");
    stamp.type = "button";
    stamp.className = "ts";
    stamp.dataset.t = String(segment.start || 0);
    stamp.textContent = fmtTime(segment.start);

    const body = document.createElement("span");
    body.className = "t-text";
    if (needle) {
      const lower = text.toLowerCase();
      let index = lower.indexOf(needle);
      let cursor = 0;
      let html = "";
      while (index !== -1) {
        html += escapeHtml(text.slice(cursor, index));
        html += "<mark>" + escapeHtml(text.slice(index, index + needle.length)) + "</mark>";
        cursor = index + needle.length;
        index = lower.indexOf(needle, cursor);
      }
      html += escapeHtml(text.slice(cursor));
      body.innerHTML = html;
    } else {
      body.textContent = text;
    }

    line.appendChild(stamp);
    line.appendChild(body);
    fragment.appendChild(line);
  }

  host.appendChild(fragment);
  $("transcript-count").textContent = needle
    ? shown + " of " + segments.length + " lines"
    : segments.length + " lines";
}

function renderMeta(video) {
  $("video-title").textContent = video.title || "Untitled video";
  const bits = [];
  if (video.channel) bits.push(video.channel);
  if (video.duration_seconds) bits.push(fmtTime(video.duration_seconds));
  bits.push(video.platform === "youtube" ? "YouTube" : video.platform === "facebook" ? "Facebook" : "Video");
  if (video.language) bits.push(video.language);
  if (video.word_count) bits.push(video.word_count.toLocaleString() + " words");
  if (video.analysis_mode === "llm" && video.llm_model) {
    bits.push("map by " + video.llm_model);
  } else if (video.analysis_mode === "extractive") {
    bits.push("offline extract (no model)");
  }
  $("video-meta").textContent = bits.join(" · ");
  $("source-link").href = video.url;
  const exportMenu = $("export-menu");
  if (exportMenu) {
    // Exports are built from the stored transcript, so they only make sense
    // once the video is ready.
    exportMenu.hidden = video.status !== "ready";
    exportMenu.querySelectorAll("[data-export]").forEach((a) => {
      a.href = "/api/videos/" + encodeURIComponent(video.id) + "/export?format=" + a.dataset.export;
    });
  }
  document.title = (video.title || "VidMind") + " - VidMind";
}

function renderStatus(video) {
  const card = $("status-card");
  const active = video.status === "queued" || video.status === "fetching" ||
    video.status === "transcribing" || video.status === "analyzing";
  const failed = video.status === "failed";
  card.hidden = !(active || failed);
  card.classList.toggle("failed", failed);
  $("status-bar").style.width = (video.progress || 0) + "%";
  $("status-percent").textContent = (video.progress || 0) + "%";
  $("retry-button").hidden = !failed;

  if (failed) {
    $("status-stage").textContent = "That did not work";
    $("status-note").textContent = video.error || "Unknown error.";
    $("status-note").classList.remove("muted");
    return;
  }
  const labels = {
    queued: "Queued",
    fetching: "Fetching the video",
    transcribing: "Transcribing the audio",
    analyzing: "Writing the summary and the map",
  };
  $("status-stage").textContent = labels[video.status] || "Working";
  $("status-note").textContent = video.stage_message || "You can leave this page, it keeps working.";
}

function renderChat(messages) {
  const log = $("chat-log");
  log.innerHTML = "";
  for (const message of messages) {
    const wrapper = document.createElement("div");
    wrapper.className = "msg " + message.role;

    const body = document.createElement("div");
    body.className = "msg-body";
    if (message.role === "assistant") {
      body.innerHTML = renderMarkdown(message.content);
    } else {
      body.textContent = message.content;
    }
    wrapper.appendChild(body);

    if (message.citations && message.citations.length) {
      const cites = document.createElement("div");
      cites.className = "msg-cites";
      for (const citation of message.citations) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "ts";
        button.dataset.t = String(citation.seconds);
        button.textContent = citation.timestamp;
        button.title = citation.text || "";
        cites.appendChild(button);
      }
      wrapper.appendChild(cites);
    }
    log.appendChild(wrapper);
  }
  log.scrollTop = log.scrollHeight;
}

function renderSuggestions(video) {
  const host = $("chat-suggestions");
  host.innerHTML = "";
  if (!video || video.status !== "ready") return;
  const questions = [
    "What is the main point?",
    "Summarise the first two minutes.",
    "What does the speaker say about numbers?",
    "What should I do after watching?",
  ];
  for (const question of questions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "suggestion";
    button.textContent = question;
    button.addEventListener("click", () => {
      $("chat-input").value = question;
      $("chat-form").dispatchEvent(new Event("submit", { cancelable: true }));
    });
    host.appendChild(button);
  }
}

/* ------------------------------------------------------------------ */
/* views                                                               */
/* ------------------------------------------------------------------ */
function showHome() {
  stopPolling();
  $("home").hidden = false;
  $("viewer").hidden = true;
  Player.reset();
  state.video = null;
  state.transcript = [];
  if (location.hash) history.replaceState(null, "", location.pathname);
  loadRecent();
}

async function openVideo(videoId) {
  stopPolling();
  $("home").hidden = true;
  $("viewer").hidden = false;
  try {
    const video = await api("/api/videos/" + videoId);
    state.video = video;
    // pushState so the browser's back button returns to the home page.
    if (location.hash !== "#/v/" + videoId) history.pushState(null, "", "#/v/" + videoId);
    renderMeta(video);
    renderStatus(video);
    Player.load(video.player);

    if (video.status === "ready") {
      $("summary").innerHTML = "";
      renderSummary(video.summary_markdown, video.chapters);
      renderMindmap(video.mindmap);
      const transcript = await api("/api/videos/" + videoId + "/transcript");
      state.transcript = transcript.segments || [];
      renderTranscript(state.transcript, "");
      const messages = await api("/api/videos/" + videoId + "/messages");
      renderChat(messages.messages || []);
      renderSuggestions(video);
    } else {
      $("mindmap").innerHTML = '<p class="muted small">The map appears when the video is ready.</p>';
      $("summary").innerHTML = "";
      $("transcript").innerHTML = "";
      if (video.status !== "failed") startPolling(videoId);
    }
  } catch (error) {
    toast(error.message);
    showHome();
  }
}

function startPolling(videoId) {
  stopPolling();
  let failures = 0;
  let inFlight = false;
  state.poll = setInterval(async () => {
    if (inFlight) return; // a slow response must not pile up requests
    inFlight = true;
    try {
      const video = await api("/api/videos/" + videoId);
      failures = 0;
      if (!state.video || state.video.id !== videoId) { stopPolling(); return; }
      state.video = video;
      renderStatus(video);
      if (video.status === "ready") {
        stopPolling();
        toast("Ready.");
        openVideo(videoId);
      } else if (video.status === "failed") {
        stopPolling();
      }
    } catch (error) {
      // Ride out a brief network blip or a server restart instead of
      // freezing the progress bar on the first error.
      failures += 1;
      if (failures >= 8) {
        stopPolling();
        toast("Lost contact with the server. Reload the page to check on this video.", 7000);
      }
    } finally {
      inFlight = false;
    }
  }, 1500);
}

function stopPolling() {
  if (state.poll) { clearInterval(state.poll); state.poll = null; }
}

/* Search across every ready video: which ones talk about it, and where. */
let librarySeq = 0;
async function searchLibrary(query) {
  const host = $("library-results");
  const mine = ++librarySeq;
  if (!query.trim()) { host.hidden = true; host.innerHTML = ""; $("recent-cards").hidden = false; return; }
  let data;
  try {
    data = await api("/api/search?q=" + encodeURIComponent(query));
  } catch (error) {
    return;
  }
  if (mine !== librarySeq) return; // a newer search started
  $("recent-cards").hidden = true;
  host.hidden = false;
  const results = data.results || [];
  if (!results.length) {
    host.innerHTML = '<p class="muted small">Nothing in your videos says that.</p>';
    return;
  }
  host.innerHTML = results.map((r) => {
    const v = r.video;
    const moments = (r.matches || []).map((m) =>
      '<li><button class="lib-hit" type="button" data-video="' + escapeHtml(v.id) + '" data-at="' +
      Math.floor(Number(m.start) || 0) + '"><span class="lib-time">' + fmtTime(m.start) + "</span> " +
      escapeHtml(m.text) + "</button></li>").join("");
    const more = r.total > (r.matches || []).length ? '<p class="muted small">and ' + (r.total - r.matches.length) + " more</p>" : "";
    return '<div class="lib-result"><button class="lib-title" type="button" data-video="' + escapeHtml(v.id) + '">' +
      escapeHtml(v.title) + '</button><span class="muted small"> ' + escapeHtml(v.channel || "") +
      " · " + r.total + (r.total === 1 ? " moment" : " moments") + "</span><ul>" + moments + "</ul>" + more + "</div>";
  }).join("");
}

async function loadRecent() {
  try {
    const data = await api("/api/videos?limit=12");
    const videos = (data.videos || []).filter((video) => video.status !== "failed");
    const host = $("recent-cards");
    host.innerHTML = "";
    $("recent").hidden = videos.length === 0;
    for (const video of videos) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "card";
      card.addEventListener("click", () => openVideo(video.id));

      const thumb = document.createElement("img");
      thumb.className = "card-thumb";
      thumb.loading = "lazy";
      thumb.alt = "";
      if (video.thumbnail_url) thumb.src = video.thumbnail_url;

      const body = document.createElement("div");
      body.className = "card-body";
      const title = document.createElement("p");
      title.className = "card-title";
      title.textContent = video.title || "Untitled video";
      const meta = document.createElement("p");
      meta.className = "card-meta";
      meta.textContent = (video.duration_seconds ? fmtTime(video.duration_seconds) + " · " : "") +
        (video.status === "ready" ? "ready" : video.status);
      body.appendChild(title);
      body.appendChild(meta);

      card.appendChild(thumb);
      card.appendChild(body);
      host.appendChild(card);
    }
  } catch (error) {
    /* the list is optional */
  }
}

async function submitUrl(event) {
  event.preventDefault();
  const input = $("url-input");
  const value = input.value.trim();
  if (!value) { input.focus(); return; }
  const button = $("url-submit");
  button.disabled = true;
  button.textContent = "Starting...";
  try {
    if (/youtube\.com\/playlist\?/i.test(value)) {
      // A playlist queues every video; the first one opens and the rest show
      // up in the recent list as they finish.
      const playlist = await api("/api/playlists", {
        method: "POST",
        body: JSON.stringify({ url: value }),
      });
      input.value = "";
      toast("Mapping " + playlist.count + (playlist.count === 1 ? " video" : " videos") + " from " + playlist.title, 6000);
      if (playlist.videos && playlist.videos.length) await openVideo(playlist.videos[0].id);
      return;
    }
    const video = await api("/api/videos", {
      method: "POST",
      body: JSON.stringify({ url: value }),
    });
    input.value = "";
    await openVideo(video.id);
  } catch (error) {
    toast(error.message, 7000);
  } finally {
    button.disabled = false;
    button.textContent = "Make the map";
  }
}

async function ask(event) {
  event.preventDefault();
  if (state.busy) return;
  const input = $("chat-input");
  const question = input.value.trim();
  if (!question || !state.video) return;

  state.busy = true;
  input.value = "";
  const button = $("chat-submit");
  button.disabled = true;
  button.textContent = "...";

  const log = $("chat-log");
  const optimistic = document.createElement("div");
  optimistic.className = "msg user";
  optimistic.innerHTML = '<div class="msg-body"></div>';
  optimistic.querySelector(".msg-body").textContent = question;
  log.appendChild(optimistic);
  log.scrollTop = log.scrollHeight;

  try {
    const data = await api("/api/videos/" + state.video.id + "/chat", {
      method: "POST",
      body: JSON.stringify({ question }),
    });
    const messages = await api("/api/videos/" + state.video.id + "/messages");
    renderChat(messages.messages || []);
    if (data.note) toast(data.note, 6000);
  } catch (error) {
    toast(error.message, 7000);
    optimistic.remove();
  } finally {
    state.busy = false;
    button.disabled = false;
    button.textContent = "Ask";
  }
}

/* ------------------------------------------------------------------ */
/* wiring                                                              */
/* ------------------------------------------------------------------ */
document.addEventListener("click", (event) => {
  const hit = event.target.closest(".lib-hit, .lib-title");
  if (hit) {
    const at = hit.dataset.at;
    openVideo(hit.dataset.video).then(() => { if (at != null) Player.seek(Number(at)); });
    return;
  }
  const stamp = event.target.closest(".ts");
  if (stamp) {
    Player.seek(Number(stamp.dataset.t));
    return;
  }
  const tab = event.target.closest(".tab");
  if (tab) {
    document.querySelectorAll(".tab").forEach((el) => el.classList.toggle("is-active", el === tab));
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("is-active", panel.id === "panel-" + tab.dataset.tab);
    });
  }
});

$("url-form").addEventListener("submit", submitUrl);
$("chat-form").addEventListener("submit", ask);
$("brand").addEventListener("click", (event) => { event.preventDefault(); showHome(); });

$("transcript-search").addEventListener("input", (event) => {
  renderTranscript(state.transcript, event.target.value);
});

$("map-expand").addEventListener("click", () => {
  document.querySelectorAll(".mm-children").forEach((el) => { el.hidden = false; });
  document.querySelectorAll(".mm-toggle").forEach((el) => el.classList.remove("collapsed"));
});

$("map-collapse").addEventListener("click", () => {
  document.querySelectorAll(".mm-node[data-depth='1'] .mm-children").forEach((el) => { el.hidden = true; });
  document.querySelectorAll(".mm-node[data-depth='1'] > .mm-row .mm-toggle").forEach((el) => el.classList.add("collapsed"));
});

$("recent-clear").addEventListener("click", () => { $("recent").hidden = true; });

$("retry-button").addEventListener("click", async () => {
  if (!state.video) return;
  const button = $("retry-button");
  button.disabled = true;
  try {
    await api("/api/videos/" + state.video.id + "/retry", { method: "POST" });
    await openVideo(state.video.id);
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
});

$("delete-button").addEventListener("click", async () => {
  if (!state.video) return;
  if (!confirm("Delete this video, its transcript and its map?")) return;
  try {
    await api("/api/videos/" + state.video.id, { method: "DELETE" });
    showHome();
    toast("Deleted.");
  } catch (error) { toast(error.message); }
});

$("chat-clear").addEventListener("click", async () => {
  if (!state.video) return;
  try {
    await api("/api/videos/" + state.video.id + "/messages", { method: "DELETE" });
    renderChat([]);
  } catch (error) { toast(error.message); }
});

async function loadHealth() {
  try {
    const health = await api("/api/health");
    state.settings = health;
    const dot = $("health-dot");
    const text = $("health-text");
    if (health.llm_configured) {
      dot.className = "dot ok";
      text.textContent = health.llm_provider + " · " + (health.llm_model || "model");
    } else {
      dot.className = "dot warn";
      text.textContent = "no model (offline extract)";
      $("hero-hint").textContent =
        "Running without a language model: you get the transcript, an extract and transcript search. " +
        "Start Ollama (see the README) for written summaries and chat.";
    }
    if (health.allow_any_url) {
      $("hero-hint").textContent += " Any link yt-dlp supports is accepted.";
    }
  } catch (error) {
    $("health-text").textContent = "offline";
  }
}

function route() {
  const match = location.hash.match(/^#\/v\/([a-f0-9]+)/);
  if (match) {
    if (!state.video || state.video.id !== match[1]) openVideo(match[1]);
  } else if (state.video) {
    showHome();
  } else {
    $("home").hidden = false;
    loadRecent();
  }
}

function boot() {
  loadHealth();
  route();
  window.addEventListener("hashchange", route);
}

boot();

(() => {
  const form = $("library-form");
  const input = $("library-input");
  if (!form || !input) return;
  let timer;
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => searchLibrary(input.value), 200);
  });
  form.addEventListener("submit", (event) => { event.preventDefault(); searchLibrary(input.value); });
})();
