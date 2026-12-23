const state = {
  config: {},
  models: [],
  localFiles: [],
  downloads: [],
  incompleteDownloads: [],
  plugins: [],
  tasks: [],
  conversations: [],
  activeConvId: null,
  activeAbortController: null,
  activeRunId: null,
  cancelRequested: false,
  showArchived: false,
  profiles: [],
  pendingAttachments: [],
  usageStats: null,
  systemInfo: null,
  journal: [],
  busy: false,
};

let downloadPollTimer = null;

let voiceStatus = null;
let voiceMode = "idle";
let voicePromptOpen = false;
let voiceErrorDismissed = false;
let voiceDownloadHidden = false;
let voiceTimer = null;
let voicePollTimer = null;
let voiceRecordStartedAt = 0;

let toastTimer = null;

function showToast(text, isError = false) {
  const el = document.getElementById("toast-banner");
  el.textContent = text;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 4000);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = {};
  try {
    data = await res.json();
  } catch {
    data = {};
  }
  if (!res.ok) {
    throw new Error(data.detail || `Erreur serveur (${res.status})`);
  }
  return data;
}

function showStatus(el, text, isError = false) {
  el.textContent = text;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
}

function getActiveConversation() {
  return (
    state.conversations.find((c) => c.id === state.activeConvId) ||
    state.conversations.find((c) => !c.archived) ||
    state.conversations[0] ||
    null
  );
}

/* --- Theme & apparence --- */
const THEME_MODES = ["light", "dark", "system"];
const THEME_ACCENTS = ["teal", "blue", "amber", "violet"];
let themeAnimTimer = null;

function prefersDarkScheme() {
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}

function resolveTheme(theme) {
  if (theme === "system") return prefersDarkScheme() ? "dark" : "light";
  return theme === "dark" ? "dark" : "light";
}

function flashThemeTransition() {
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const root = document.documentElement;
  root.classList.add("theme-anim");
  clearTimeout(themeAnimTimer);
  themeAnimTimer = setTimeout(() => root.classList.remove("theme-anim"), 280);
}

function applyTheme(theme, cfg = state.config) {
  const wanted = theme === undefined ? cfg.theme : theme;
  const mode = resolveTheme(wanted);
  const root = document.documentElement;
  const previous = root.getAttribute("data-theme");
  root.setAttribute("data-theme", mode);
  root.setAttribute("data-accent", THEME_ACCENTS.includes(cfg.theme_accent) ? cfg.theme_accent : "teal");
  root.setAttribute("data-contrast", cfg.theme_high_contrast ? "high" : "normal");
  root.setAttribute("data-variant", cfg.theme_variant === "deep" ? "deep" : "classic");
  root.setAttribute("data-density", cfg.ui_density === "compact" ? "compact" : "comfortable");
  if (previous && previous !== mode) flashThemeTransition();
  const btn = document.getElementById("theme-toggle-btn");
  if (btn) {
    const label = mode === "dark" ? "Passer en thème clair" : "Passer en thème sombre";
    btn.title = label;
    btn.setAttribute("aria-label", label);
  }
}

function syncAppearanceControls() {
  const cfg = state.config || {};
  const checked = (name, value) => {
    const el = document.querySelector(`#appearance-card input[name="${name}"][value="${value}"]`);
    if (el) el.checked = true;
  };
  checked("theme", THEME_MODES.includes(cfg.theme) ? cfg.theme : "light");
  checked("accent", THEME_ACCENTS.includes(cfg.theme_accent) ? cfg.theme_accent : "teal");
  checked("variant", cfg.theme_variant === "deep" ? "deep" : "classic");
  checked("density", cfg.ui_density === "compact" ? "compact" : "comfortable");
  const contrast = document.getElementById("a-contrast");
  if (contrast) contrast.checked = Boolean(cfg.theme_high_contrast);
}

async function updateAppearance(patch) {
  const previous = { ...state.config };
  state.config = { ...state.config, ...patch };
  applyTheme(state.config.theme, state.config);
  syncAppearanceControls();
  try {
    const res = await api("/api/config", { method: "POST", body: JSON.stringify(patch) });
    state.config = res.config;
    applyTheme(state.config.theme, state.config);
    syncAppearanceControls();
  } catch (err) {
    state.config = previous;
    applyTheme(state.config.theme, state.config);
    syncAppearanceControls();
    showToast(err.message, true);
  }
}

/* --- Barre latérale repliable --- */
const SIDEBAR_STORAGE_KEY = "baubSidebarCollapsed";

function applySidebarState(collapsed) {
  const layout = document.querySelector(".layout");
  const btn = document.getElementById("sidebar-toggle-btn");
  if (layout) layout.classList.toggle("sidebar-collapsed", collapsed);
  if (btn) {
    const label = collapsed ? "Déplier la barre latérale" : "Replier la barre latérale";
    btn.title = label;
    btn.setAttribute("aria-label", label);
    btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
  }
}

function initSidebarState() {
  let collapsed = false;
  try {
    collapsed = localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
  } catch {
    collapsed = false;
  }
  applySidebarState(collapsed);
}

/* --- Safe Offline Markdown Renderer --- */
function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInlineMarkdown(escaped) {
  let out = escaped;
  const codeSpans = [];
  out = out.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000ICODE${idx}\u0000`;
  });

  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

  out = out.replace(/\u0000ICODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)]);
  return out;
}

function isTableSeparator(line) {
  return line.includes("|") && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(line);
}

function splitTableRow(line) {
  let t = line.trim();
  if (t.startsWith("|")) t = t.slice(1);
  if (t.endsWith("|")) t = t.slice(0, -1);
  return t.split("|");
}

function renderMarkdown(rawText) {
  const text = String(rawText || "").replace(/\r\n/g, "\n");
  const codeBlocks = [];
  const withPlaceholders = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const safeLang = escapeHtml(lang || "code");
    const safeCode = escapeHtml(code.replace(/\n$/, ""));
    codeBlocks.push(
      `<div class="code-block"><div class="code-block-header"><span>${safeLang}</span><button type="button" class="code-copy-btn">Copier</button></div><pre><code>${safeCode}</code></pre></div>`
    );
    return `\n\u0000CBLOCK${idx}\u0000\n`;
  });

  const lines = withPlaceholders.split("\n");
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) {
      html.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      html.push("</ol>");
      inOl = false;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const blockMatch = line.match(/^\u0000CBLOCK(\d+)\u0000$/);
    if (blockMatch) {
      closeLists();
      html.push(codeBlocks[Number(blockMatch[1])]);
      continue;
    }

    if (!line.trim()) {
      closeLists();
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      closeLists();
      const header = splitTableRow(line);
      const aligns = splitTableRow(lines[i + 1]).map((c) => {
        const t = c.trim();
        return t.startsWith(":") && t.endsWith(":") ? "center" : t.endsWith(":") ? "right" : "";
      });
      const rows = [];
      let j = i + 2;
      while (j < lines.length && lines[j].trim() && lines[j].includes("|")) {
        rows.push(splitTableRow(lines[j]));
        j++;
      }
      const cell = (tag, text, k) =>
        `<${tag}${aligns[k] ? ` style="text-align:${aligns[k]}"` : ""}>${formatInlineMarkdown(escapeHtml(text.trim()))}</${tag}>`;
      html.push(
        `<div class="table-wrap"><table><thead><tr>${header.map((h, k) => cell("th", h, k)).join("")}</tr></thead>` +
          `<tbody>${rows.map((r) => `<tr>${r.map((c, k) => cell("td", c, k)).join("")}</tr>`).join("")}</tbody></table></div>`
      );
      i = j - 1;
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      closeLists();
      const level = headingMatch[1].length;
      html.push(`<h${level}>${formatInlineMarkdown(escapeHtml(headingMatch[2]))}</h${level}>`);
      continue;
    }

    if (/^---+$/.test(line.trim())) {
      closeLists();
      html.push("<hr />");
      continue;
    }

    const quoteMatch = line.match(/^>\s?(.*)$/);
    if (quoteMatch) {
      closeLists();
      html.push(`<blockquote>${formatInlineMarkdown(escapeHtml(quoteMatch[1]))}</blockquote>`);
      continue;
    }

    const ulMatch = line.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        html.push("<ul>");
        inUl = true;
      }
      html.push(`<li>${formatInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
      continue;
    }

    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        html.push("<ol>");
        inOl = true;
      }
      html.push(`<li>${formatInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
      continue;
    }

    closeLists();
    html.push(`<p>${formatInlineMarkdown(escapeHtml(line))}</p>`);
  }

  closeLists();
  return html.join("");
}

function attachCodeCopyHandlers(container) {
  container.querySelectorAll(".code-copy-btn").forEach((btn) => {
    btn.onclick = async () => {
      const codeEl = btn.closest(".code-block")?.querySelector("pre code");
      if (!codeEl) return;
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        btn.textContent = "Copié !";
        setTimeout(() => {
          btn.textContent = "Copier";
        }, 1500);
      } catch {
        showToast("Impossible de copier dans le presse-papiers.", true);
      }
    };
  });
}

/* --- Navigation --- */
function switchView(view) {
  const target = document.getElementById(`view-${view}`);
  if (!target) return;
  closeTopbarMenu();
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v === target));
  if (view === "settings") {
    loadMemory();
    loadUsageStats();
    refreshVoiceStatus();
  }
  if (view === "models") {
    refreshSystemInfo();
    refreshLocalFiles();
  }
  if (view === "plugins") {
    loadJournal();
  }
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

/* --- Rendering --- */
function renderAll() {
  applyTheme(state.config.theme);
  renderConversations();
  renderModelSelect();
  renderQuickTasks();
  renderMessages();
  renderModelsView();
  renderDownloadsSection();
  renderPluginsView();
  renderSettingsView();
  renderProfileSelect();
  renderProfilesList();
  loadMemory();
  loadUsageStats();
  refreshSystemInfo();
  refreshVoiceStatus();
}

function syncConversationModelFilter() {
  const sel = document.getElementById("conv-filter-model");
  if (!sel) return;
  const current = sel.value || "all";
  const names = new Set();
  state.conversations.forEach((c) => {
    (c.messages || []).forEach((m) => {
      if (m.role !== "assistant") return;
      if (m.model_name) names.add(m.model_name);
      (m.variants || []).forEach((v) => {
        if (v && v.model_name) names.add(v.model_name);
      });
    });
  });
  const sorted = Array.from(names).sort((a, b) => a.localeCompare(b, "fr"));
  sel.innerHTML = "";
  const all = document.createElement("option");
  all.value = "all";
  all.textContent = "Tous les modèles";
  sel.appendChild(all);
  sorted.forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    sel.appendChild(opt);
  });
  sel.value = sorted.includes(current) ? current : "all";
}

function conversationMatchesFilters(conv) {
  const dateFilter = document.getElementById("conv-filter-date")?.value || "all";
  if (dateFilter !== "all") {
    const created = Date.parse(conv.created_at || "");
    if (Number.isNaN(created)) return false;
    const now = new Date();
    const dayMs = 24 * 60 * 60 * 1000;
    if (dateFilter === "today") {
      const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
      if (created < start) return false;
    } else if (dateFilter === "7d" && created < now.getTime() - 7 * dayMs) {
      return false;
    } else if (dateFilter === "30d" && created < now.getTime() - 30 * dayMs) {
      return false;
    }
  }
  const modelFilter = document.getElementById("conv-filter-model")?.value || "all";
  if (modelFilter !== "all") {
    const matchesModel = (conv.messages || []).some((m) => {
      if (m.role !== "assistant") return false;
      if (m.model_name === modelFilter) return true;
      return (m.variants || []).some((v) => v && v.model_name === modelFilter);
    });
    if (!matchesModel) return false;
  }
  return true;
}

function renderConversations() {
  const ul = document.getElementById("conv-list");
  ul.innerHTML = "";
  const active = getActiveConversation();
  if (active) state.activeConvId = active.id;

  syncConversationModelFilter();
  const base = state.conversations.filter(conversationMatchesFilters);
  const hasFilter =
    (document.getElementById("conv-filter-date")?.value || "all") !== "all" ||
    (document.getElementById("conv-filter-model")?.value || "all") !== "all";
  const rawQuery = (document.getElementById("conv-search")?.value || "").trim();
  const query = foldSearchText(rawQuery);

  if (query) {
    const matches = base.filter((c) => conversationMatches(c, query));
    if (matches.length === 0) {
      const empty = document.createElement("li");
      empty.className = "conv-empty";
      empty.textContent = "Aucune discussion ne correspond.";
      ul.appendChild(empty);
      return;
    }
    sortByPinned(matches).forEach((c) => ul.appendChild(buildConversationItem(c, query)));
    return;
  }

  const activeList = sortByPinned(base.filter((c) => !c.archived));
  const archivedList = sortByPinned(base.filter((c) => c.archived));

  if (activeList.length === 0) {
    const empty = document.createElement("li");
    empty.className = "conv-empty";
    empty.textContent = hasFilter ? "Aucune discussion ne correspond aux filtres." : "Aucune discussion active.";
    ul.appendChild(empty);
  }
  activeList.forEach((c) => ul.appendChild(buildConversationItem(c, query)));

  if (archivedList.length > 0) {
    if (active && active.archived) state.showArchived = true;
    const headerLi = document.createElement("li");
    headerLi.className = "conv-archive-header";
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "conv-archive-toggle";
    toggle.setAttribute("aria-expanded", state.showArchived ? "true" : "false");
    const caret = document.createElement("span");
    caret.className = "conv-archive-caret";
    caret.textContent = state.showArchived ? "▾" : "▸";
    const label = document.createElement("span");
    label.textContent = `Archivées (${archivedList.length})`;
    toggle.append(caret, label);
    toggle.onclick = () => {
      state.showArchived = !state.showArchived;
      renderConversations();
    };
    headerLi.appendChild(toggle);
    ul.appendChild(headerLi);

    if (state.showArchived) {
      archivedList.forEach((c) => ul.appendChild(buildConversationItem(c, query)));
    }
  }
}

function foldSearchText(text) {
  return String(text || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
}

function foldWithMap(text) {
  const raw = String(text || "");
  let folded = "";
  const starts = [];
  for (let i = 0; i < raw.length; i++) {
    const part = raw[i].normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
    for (let j = 0; j < part.length; j++) {
      folded += part[j];
      starts.push(i);
    }
  }
  starts.push(raw.length);
  return { folded, starts };
}

function buildExcerpt(text, query) {
  const raw = String(text || "").replace(/\s+/g, " ").trim();
  if (!raw) return null;
  const { folded, starts } = foldWithMap(raw);
  const idx = folded.indexOf(query);
  if (idx < 0) return null;
  const start = starts[idx];
  const end = starts[Math.min(idx + query.length, starts.length - 1)];
  const from = Math.max(0, start - 38);
  const to = Math.min(raw.length, end + 74);
  return `${from > 0 ? "…" : ""}${raw.slice(from, to).trim()}${to < raw.length ? "…" : ""}`;
}

function conversationMatches(conv, query) {
  if (foldSearchText(conv.title).includes(query)) return true;
  return (conv.messages || []).some((m) => foldSearchText(m.content).includes(query));
}

function sortByPinned(conversations) {
  return [...conversations].sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)));
}

function appendHighlightedText(el, text, query) {
  const raw = String(text || "");
  if (!query) {
    el.textContent = raw;
    return;
  }
  const { folded, starts } = foldWithMap(raw);
  let pos = 0;
  let searchFrom = 0;
  let found = false;
  while (true) {
    const idx = folded.indexOf(query, searchFrom);
    if (idx < 0) break;
    const start = starts[idx];
    const end = starts[Math.min(idx + query.length, starts.length - 1)];
    if (end <= start) break;
    found = true;
    if (start > pos) el.appendChild(document.createTextNode(raw.slice(pos, start)));
    const mark = document.createElement("mark");
    mark.textContent = raw.slice(start, end);
    el.appendChild(mark);
    pos = end;
    searchFrom = idx + query.length;
  }
  if (!found) {
    el.textContent = raw;
    return;
  }
  if (pos < raw.length) el.appendChild(document.createTextNode(raw.slice(pos)));
}

async function patchConversation(convId, patch) {
  const data = await api(`/api/conversations/${convId}`, {
    method: "PATCH",
    body: JSON.stringify(patch),
  });
  state.conversations = data.conversations;
  return data.conversation;
}

function buildConversationItem(c, query) {
  const li = document.createElement("li");
  li.className = `conv-item ${c.id === state.activeConvId ? "active" : ""} ${c.pinned ? "pinned" : ""} ${
    c.archived ? "archived" : ""
  }`;

  const main = document.createElement("div");
  main.className = "conv-main";
  main.onclick = () => {
    state.activeConvId = c.id;
    renderConversations();
    renderMessages();
  };

  const titleRow = document.createElement("div");
  titleRow.className = "conv-title-row";
  if (c.pinned) {
    const pinMark = document.createElement("span");
    pinMark.className = "conv-pin-mark";
    pinMark.textContent = "★";
    pinMark.title = "Discussion épinglée";
    titleRow.appendChild(pinMark);
  }
  const span = document.createElement("span");
  span.className = "conv-title";
  appendHighlightedText(span, c.title || "Discussion", query);
  titleRow.appendChild(span);
  if (c.archived) {
    const badge = document.createElement("span");
    badge.className = "conv-badge";
    badge.textContent = "Archivée";
    titleRow.appendChild(badge);
  }
  main.appendChild(titleRow);

  if (query) {
    let excerpt = null;
    for (const m of c.messages || []) {
      excerpt = buildExcerpt(m.content, query);
      if (excerpt) break;
    }
    if (excerpt) {
      const snippet = document.createElement("div");
      snippet.className = "conv-snippet";
      appendHighlightedText(snippet, excerpt, query);
      main.appendChild(snippet);
    }
  }

  const actions = document.createElement("div");
  actions.className = "conv-actions";

  const pinBtn = document.createElement("button");
  pinBtn.type = "button";
  pinBtn.className = `conv-act-btn ${c.pinned ? "active" : ""}`;
  pinBtn.textContent = c.pinned ? "★" : "☆";
  pinBtn.title = c.pinned ? "Désépingler" : "Épingler";
  pinBtn.setAttribute("aria-label", pinBtn.title);
  pinBtn.onclick = async (e) => {
    e.stopPropagation();
    try {
      await patchConversation(c.id, { pinned: !c.pinned });
      renderConversations();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  const renameBtn = document.createElement("button");
  renameBtn.className = "conv-act-btn";
  renameBtn.textContent = "✎";
  renameBtn.title = "Renommer";
  renameBtn.setAttribute("aria-label", "Renommer la discussion");
  renameBtn.onclick = async (e) => {
    e.stopPropagation();
    const nextTitle = window.prompt("Nouveau titre de la discussion :", c.title || "");
    if (!nextTitle || !nextTitle.trim()) return;
    try {
      await patchConversation(c.id, { title: nextTitle.trim() });
      renderConversations();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  const archiveBtn = document.createElement("button");
  archiveBtn.type = "button";
  archiveBtn.className = "conv-act-btn";
  archiveBtn.title = c.archived ? "Restaurer la discussion" : "Archiver la discussion";
  archiveBtn.setAttribute("aria-label", archiveBtn.title);
  archiveBtn.innerHTML = c.archived
    ? '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>'
    : '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16v13H4z"/><path d="M3 3h18v4H3z"/><path d="M10 11h4"/></svg>';
  archiveBtn.onclick = async (e) => {
    e.stopPropagation();
    try {
      const nextArchived = !c.archived;
      await patchConversation(c.id, { archived: nextArchived });
      if (nextArchived && state.activeConvId === c.id) {
        const next = state.conversations.find((x) => !x.archived) || null;
        state.activeConvId = next?.id || null;
      } else if (!nextArchived) {
        state.showArchived = true;
      }
      renderConversations();
      renderMessages();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  const delBtn = document.createElement("button");
  delBtn.className = "conv-del";
  delBtn.textContent = "✕";
  delBtn.title = "Supprimer";
  delBtn.setAttribute("aria-label", "Supprimer la discussion");
  delBtn.onclick = async (e) => {
    e.stopPropagation();
    try {
      const data = await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      state.conversations = data.conversations;
      if (state.activeConvId === c.id) {
        const next = state.conversations.find((x) => !x.archived) || state.conversations[0] || null;
        state.activeConvId = next?.id || null;
      }
      renderConversations();
      renderMessages();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  actions.append(pinBtn, renameBtn, archiveBtn, delBtn);
  li.append(main, actions);
  return li;
}

function renderModelSelect() {
  const sel = document.getElementById("model-select");
  const badge = document.getElementById("model-badge");
  sel.innerHTML = "";

  state.models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    const tag = m.location === "server" ? "Serveur" : "Local";
    opt.textContent = `[${tag}] ${m.name}`;
    if (m.id === state.config.active_model_id) opt.selected = true;
    sel.appendChild(opt);
  });

  const active = state.models.find((m) => m.id === sel.value);
  if (active) {
    badge.textContent = active.location === "server" ? "Serveur distant" : "IA Locale";
    badge.className = `badge ${active.location === "server" ? "server" : "local"}`;
  }

  document.getElementById("agent-toggle").checked = Boolean(state.config.agent_mode_default);
}

function renderQuickTasks() {
  const bar = document.getElementById("quick-tasks");
  const section = document.getElementById("quick-tasks-section");
  bar.innerHTML = "";
  if (section) section.classList.toggle("hidden", state.tasks.length === 0);
  state.tasks.forEach((t) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-task-btn";
    btn.textContent = t.title;
    btn.title = t.prompt;
    btn.onclick = () => {
      closeTopbarMenu();
      sendMessage(t.prompt, t.use_agent);
    };
    bar.appendChild(btn);
  });
}

const STEP_STATUS_LABELS = {
  ok: "Terminé",
  error: "Erreur",
  refused: "Refusé",
  running: "En cours…",
  confirm: "En attente de confirmation",
};

function formatStepArgs(args) {
  if (!args || typeof args !== "object" || Object.keys(args).length === 0) return "(aucun argument)";
  return JSON.stringify(args, null, 2);
}

function stepStatusOf(s) {
  if (s.status) return s.status;
  return String(s.result || "").trim().toLowerCase().startsWith("erreur") ? "error" : "ok";
}

function buildStepItem(s) {
  const status = stepStatusOf(s);
  const item = document.createElement("div");
  item.className = `step-item step-${status}`;

  const head = document.createElement("div");
  head.className = "step-head";
  const label = STEP_STATUS_LABELS[status] || STEP_STATUS_LABELS.ok;
  head.textContent = s.step
    ? `${label} · Étape ${s.step} — Outil : ${s.tool || "?"}`
    : `${label} — Outil : ${s.tool || "?"}`;
  item.appendChild(head);

  const argsLabel = document.createElement("div");
  argsLabel.className = "step-label";
  argsLabel.textContent = "Arguments";
  const argsPre = document.createElement("pre");
  argsPre.className = "step-pre";
  argsPre.textContent = formatStepArgs(s.arguments);
  item.append(argsLabel, argsPre);

  if (status !== "running" && status !== "confirm" && s.result !== undefined && s.result !== null) {
    const resLabel = document.createElement("div");
    resLabel.className = "step-label";
    resLabel.textContent = status === "error" ? "Erreur" : "Résultat";
    const resPre = document.createElement("pre");
    resPre.className = "step-pre";
    resPre.textContent = String(s.result);
    item.append(resLabel, resPre);
  }
  return item;
}

function buildStepsDetails(steps, opts = {}) {
  const details = document.createElement("details");
  details.className = "agent-steps";
  const failed = steps.filter((s) => ["error", "refused"].includes(stepStatusOf(s))).length;
  const summary = document.createElement("summary");
  summary.textContent = `Actions de l'agent (${steps.length} étape(s)${failed ? `, ${failed} en échec` : ""})`;
  details.appendChild(summary);

  steps.forEach((s) => details.appendChild(buildStepItem(s)));
  details.open = opts.open !== undefined ? opts.open : failed > 0;
  return details;
}

/* --- Tokens --- */
function formatNumber(n) {
  return Number(n || 0).toLocaleString("fr-FR");
}

function estimateTokens(text) {
  return Math.ceil(String(text || "").length / 3.5);
}

function buildUsageText(u) {
  if (!u) return "";
  const approx = u.exact === false ? "≈ " : "";
  const parts = [
    `${approx}${formatNumber(u.total_tokens)} tokens (↑ ${formatNumber(u.prompt_tokens)} · ↓ ${formatNumber(
      u.completion_tokens
    )})`,
  ];
  if (u.tokens_per_second) parts.push(`${String(u.tokens_per_second).replace(".", ",")} tok/s`);
  if (u.elapsed_seconds) parts.push(`${String(u.elapsed_seconds).replace(".", ",")} s`);
  if (u.tool_mode === "native") parts.push("outils natifs");
  else if (u.tool_mode === "text") parts.push("outils (mode texte)");
  return parts.join(" · ");
}

function updateTokenBadge() {
  const badge = document.getElementById("token-badge");
  if (!badge) return;
  const conv = getActiveConversation();
  const messages = (conv && conv.messages) || [];
  badge.classList.remove("warn", "danger");
  if (messages.length === 0) {
    badge.classList.add("hidden");
    return;
  }
  const lastWithUsage = [...messages].reverse().find((m) => m.usage);
  let used;
  let limit = null;
  let approx = false;
  if (lastWithUsage) {
    used = lastWithUsage.usage.context_used || 0;
    limit = lastWithUsage.usage.context_limit || null;
    approx = lastWithUsage.usage.exact === false;
  } else {
    used = estimateTokens(messages.map((m) => m.content || "").join(" "));
    approx = true;
  }
  const prefix = approx ? "≈ " : "";
  if (limit) {
    const pct = Math.round((used / limit) * 100);
    badge.textContent = `Contexte : ${prefix}${formatNumber(used)} / ${formatNumber(limit)} (${pct} %)`;
    if (pct >= 95) badge.classList.add("danger");
    else if (pct >= 80) badge.classList.add("warn");
    badge.title = "Tokens utilisés dans la fenêtre de contexte du modèle (dernier échange).";
  } else {
    badge.textContent = `Contexte : ${prefix}${formatNumber(used)} tokens`;
    badge.title = "Taille de la discussion (la limite du modèle n'est pas connue).";
  }
  badge.classList.remove("hidden");
}

/* --- Jauge de contexte --- */
const CONTEXT_TRIGGER_RATIO = 0.72;
let contextPopoverOpen = false;

function contextMessageChars(message) {
  let chars = String(message?.content || "").length;
  for (const att of message?.attachments || []) {
    if (!att || att.kind === "image") continue;
    if (typeof att.chars === "number") chars += att.chars;
  }
  return chars;
}

function activeContextModel() {
  const select = document.getElementById("model-select");
  const modelId = select?.value || state.config?.active_model_id;
  return (state.models || []).find((m) => m.id === modelId) || null;
}

function contextLimitForModel(model) {
  if (!model) return null;
  if (model.provider === "local_gguf") {
    const value = Number((state.config || {}).gguf_context_size) || 4096;
    return value > 0 ? value : null;
  }
  const limit = Number(model.context_limit);
  return Number.isFinite(limit) && limit > 0 ? limit : null;
}

function computeContextUsage(conv) {
  const config = state.config || {};
  const messages = (conv && conv.messages) || [];
  const maxChars = Math.max(2000, Number(config.max_context_chars) || 24000);
  const limit = contextLimitForModel(activeContextModel());
  const budget = limit ? Math.max(1500, Math.min(maxChars, Math.floor(limit * 0.45 * 3.3))) : maxChars;
  const autoSummary = config.auto_summary_enabled !== false;
  const summary = conv && conv.context_summary && autoSummary ? conv.context_summary : null;
  let covered = summary ? Math.floor(Number(summary.covered) || 0) : 0;
  const summaryText = summary ? String(summary.text || "").trim() : "";
  if (covered <= 0 || covered > messages.length || !summaryText) covered = 0;
  const recent = covered ? messages.slice(covered) : messages;
  const recentChars = recent.reduce((sum, m) => sum + contextMessageChars(m), 0);
  const summaryChars = covered ? summaryText.length : 0;
  const usedChars = recentChars + summaryChars;
  const ratio = budget > 0 ? usedChars / budget : 0;
  return {
    totalMessages: messages.length,
    recentMessages: recent.length,
    coveredMessages: covered,
    recentChars,
    summaryChars,
    usedChars,
    budgetChars: budget,
    limitTokens: limit,
    autoSummary,
    hasSummary: covered > 0,
    ratio,
    usedTokens: Math.round(usedChars / 3.3),
    budgetTokens: Math.round(budget / 3.3),
  };
}

function setContextPopoverOpen(open) {
  contextPopoverOpen = open;
  const meter = document.getElementById("context-meter");
  const popover = document.getElementById("context-popover");
  if (!meter || !popover) return;
  popover.classList.toggle("hidden", !open);
  meter.setAttribute("aria-expanded", open ? "true" : "false");
}

function contextPopoverRow(label, value) {
  const row = document.createElement("div");
  row.className = "context-popover-row";
  const labelEl = document.createElement("span");
  labelEl.className = "context-popover-label";
  labelEl.textContent = label;
  const valueEl = document.createElement("span");
  valueEl.className = "context-popover-value";
  valueEl.textContent = value;
  row.append(labelEl, valueEl);
  return row;
}

function buildContextPopover(usage, alert, displayPercent) {
  const popover = document.getElementById("context-popover");
  if (!popover) return;
  popover.innerHTML = "";
  popover.classList.remove("warn", "danger");
  if (alert.level !== "normal") popover.classList.add(alert.level);

  const head = document.createElement("div");
  head.className = "context-popover-head";
  const title = document.createElement("strong");
  title.textContent = "Contexte de la discussion";
  const percent = document.createElement("span");
  percent.className = "context-popover-percent";
  percent.textContent = displayPercent;
  head.append(title, percent);
  popover.appendChild(head);

  if (alert.title) {
    const box = document.createElement("div");
    box.className = `context-popover-alert ${alert.level}`;
    const heading = document.createElement("strong");
    heading.textContent = alert.title;
    const text = document.createElement("span");
    text.textContent = alert.text;
    box.append(heading, text);
    popover.appendChild(box);
  }

  popover.appendChild(
    contextPopoverRow(
      "Utilisé",
      `${formatNumber(usage.usedChars)} / ${formatNumber(usage.budgetChars)} car. (≈ ${formatNumber(
        usage.usedTokens
      )} / ${formatNumber(usage.budgetTokens)} tokens)`
    )
  );
  if (usage.hasSummary) {
    popover.appendChild(
      contextPopoverRow(
        "Résumé compacté",
        `${usage.coveredMessages} message${usage.coveredMessages > 1 ? "s" : ""} · ${formatNumber(
          usage.summaryChars
        )} car.`
      )
    );
    popover.appendChild(
      contextPopoverRow(
        "Messages récents",
        `${usage.recentMessages} message${usage.recentMessages > 1 ? "s" : ""} · ${formatNumber(
          usage.recentChars
        )} car.`
      )
    );
  } else {
    popover.appendChild(
      contextPopoverRow(
        "Messages",
        `${usage.recentMessages} message${usage.recentMessages > 1 ? "s" : ""} · ${formatNumber(
          usage.recentChars
        )} car.`
      )
    );
  }
  popover.appendChild(
    contextPopoverRow(
      "Fenêtre du modèle",
      usage.limitTokens ? `${formatNumber(usage.limitTokens)} tokens` : "inconnue (budget « Contexte max »)"
    )
  );
  popover.appendChild(
    contextPopoverRow(
      "Résumé automatique",
      usage.autoSummary ? `activé (seuil ${Math.round(CONTEXT_TRIGGER_RATIO * 100)} %)` : "désactivé"
    )
  );
  const note = document.createElement("div");
  note.className = "context-popover-note";
  note.textContent = "Estimation ≈ 3,3 caractères par token, hors invite système et outils.";
  popover.appendChild(note);
}

function renderContextMeter() {
  const meter = document.getElementById("context-meter");
  const fill = document.getElementById("context-meter-fill");
  const value = document.getElementById("context-meter-value");
  if (!meter || !fill || !value) return;
  const conv = getActiveConversation();
  const usage = computeContextUsage(conv);
  const visible = !!conv && usage.totalMessages > 0;
  meter.classList.toggle("hidden", !visible);
  if (!visible) {
    setContextPopoverOpen(false);
    return;
  }
  const ratio = Math.max(0, usage.ratio);
  const percent = Math.floor(ratio * 100);
  const displayPercent = percent > 999 ? "999+ %" : `${percent} %`;
  let level = "normal";
  let alertTitle = "";
  let alertText = "";
  if (ratio >= 1) {
    level = "danger";
    alertTitle = usage.autoSummary ? "Budget de contexte atteint" : "Budget de contexte dépassé";
    alertText = usage.autoSummary
      ? "Le prochain échange déclenchera le compactage automatique des anciens messages."
      : "Le résumé automatique est désactivé : activez-le dans Tâches & Réglages ou raccourcissez la discussion.";
  } else if (ratio >= CONTEXT_TRIGGER_RATIO) {
    level = "warn";
    alertTitle = usage.autoSummary ? "Compactage automatique proche" : "Contexte bien rempli";
    alertText = usage.autoSummary
      ? "Les anciens messages seront bientôt résumés automatiquement."
      : "Activez le résumé automatique dans Tâches & Réglages pour libérer le contexte.";
  }
  meter.classList.remove("warn", "danger");
  if (level !== "normal") meter.classList.add(level);
  fill.style.width = `${Math.max(0, Math.min(100, ratio * 100))}%`;
  value.textContent = displayPercent;
  const details =
    `${formatNumber(usage.usedChars)} / ${formatNumber(usage.budgetChars)} caractères` +
    (usage.limitTokens ? ` · fenêtre ${formatNumber(usage.limitTokens)} tokens` : "");
  meter.title = alertTitle
    ? `${alertTitle} — ${details}`
    : `Occupation estimée du contexte : ${details}`;
  meter.setAttribute(
    "aria-label",
    `Occupation estimée du contexte : ${displayPercent}, ${details}${alertTitle ? `. ${alertTitle}.` : ""}`
  );
  meter.setAttribute("aria-expanded", contextPopoverOpen ? "true" : "false");
  buildContextPopover(usage, { level, title: alertTitle, text: alertText }, displayPercent);
}

function showConfirmCard(container, evt, scrollBox, onDecision) {
  const card = document.createElement("div");
  card.className = "confirm-box";

  const title = document.createElement("div");
  title.className = "confirm-title";
  title.textContent = `L'agent demande l'autorisation d'utiliser l'outil « ${evt.tool} »`;

  const desc = document.createElement("div");
  desc.className = "item-sub";
  desc.textContent = evt.description || "";

  const args = document.createElement("pre");
  args.className = "confirm-args";
  args.textContent = JSON.stringify(evt.arguments, null, 2);

  const actions = document.createElement("div");
  actions.className = "row-actions";

  const status = document.createElement("div");
  status.className = "item-sub";

  const makeBtn = (label, cls, approved, always) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls;
    b.textContent = label;
    b.onclick = async () => {
      actions.querySelectorAll("button").forEach((x) => (x.disabled = true));
      try {
        await api("/api/chat/confirm", {
          method: "POST",
          body: JSON.stringify({ id: evt.id, approved, always }),
        });
        status.textContent = approved
          ? always
            ? "Autorisé (jusqu'à la fermeture de l'application)"
            : "Autorisé"
          : "Refusé";
        actions.remove();
        if (onDecision) onDecision(approved);
      } catch (err) {
        status.textContent = `Erreur : ${err.message}`;
        showToast(err.message, true);
      }
    };
    return b;
  };

  actions.append(
    makeBtn("Autoriser", "btn-primary", true, false),
    makeBtn("Toujours autoriser cet outil", "btn-secondary", true, true),
    makeBtn("Refuser", "btn-small btn-danger", false, false)
  );

  card.append(title, desc, args, actions, status);
  container.appendChild(card);
  scrollBox.scrollTop = scrollBox.scrollHeight;
}

function assistantVariantsOf(m) {
  if (Array.isArray(m.variants) && m.variants.length > 0) return m.variants;
  return [
    {
      content: m.content || "",
      steps: m.steps || [],
      model_name: m.model_name || "",
      usage: m.usage,
      interrupted: m.interrupted,
      created_at: m.created_at,
    },
  ];
}

function clampIndex(value, count) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0 || n >= count) return 0;
  return Math.floor(n);
}

function buildVariantSwitcher(count, active, onSwitch, label = "variante") {
  const nav = document.createElement("div");
  nav.className = "msg-variant-nav";
  const makeBtn = (text, target, title, disabled) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "msg-variant-btn";
    btn.textContent = text;
    btn.title = title;
    btn.setAttribute("aria-label", title);
    btn.disabled = disabled || state.busy;
    btn.onclick = () => onSwitch(target);
    return btn;
  };
  const prev = makeBtn("‹", active - 1, `${label} précédente`, active <= 0);
  const pos = document.createElement("span");
  pos.className = "msg-variant-pos";
  pos.textContent = `${active + 1}/${count}`;
  pos.title = `${label} ${active + 1} sur ${count}`;
  const next = makeBtn("›", active + 1, `${label} suivante`, active >= count - 1);
  nav.append(prev, pos, next);
  return nav;
}

async function switchMessageVariant(convId, messageIndex, variantIndex) {
  if (state.busy) return;
  state.busy = true;
  let data = null;
  try {
    data = await api(`/api/conversations/${convId}/messages/${messageIndex}/variant`, {
      method: "PATCH",
      body: JSON.stringify({ variant_index: variantIndex }),
    });
  } catch (err) {
    showToast(err.message, true);
  } finally {
    state.busy = false;
  }
  if (!data) return;
  state.conversations = data.conversations;
  if (data.conversation) state.activeConvId = data.conversation.id;
  renderConversations();
  renderMessages();
}

function createAssistantMessageElement(m, opts = {}) {
  const div = document.createElement("div");
  div.className = "msg assistant";

  const header = document.createElement("div");
  header.className = "msg-header";

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  const variants = assistantVariantsOf(m);
  const activeVariant = clampIndex(m.active_variant, variants.length);
  const activeData = variants[activeVariant] || m;
  meta.textContent = activeData.model_name || m.model_name || "Assistant";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "msg-copy-btn";
  copyBtn.textContent = "Copier";
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(m.content || "");
      copyBtn.textContent = "Copié !";
      setTimeout(() => {
        copyBtn.textContent = "Copier";
      }, 1500);
    } catch {
      showToast("Impossible de copier le message.", true);
    }
  };

  const btns = document.createElement("div");
  btns.className = "msg-header-actions";
  if (
    variants.length > 1 &&
    opts.conversationId &&
    opts.messageIndex !== undefined &&
    opts.messageIndex !== null
  ) {
    const nav = buildVariantSwitcher(
      variants.length,
      activeVariant,
      (target) => switchMessageVariant(opts.conversationId, opts.messageIndex, target),
      "variante"
    );
    btns.appendChild(nav);
  }
  if (opts.canRegenerate) {
    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "msg-copy-btn";
    regenBtn.textContent = "Régénérer";
    regenBtn.title = "Refaire la dernière réponse (l'ancienne version reste disponible)";
    regenBtn.onclick = () => sendMessage("", null, { regenerate: true });
    btns.appendChild(regenBtn);
  }
  btns.appendChild(copyBtn);
  header.append(meta, btns);
  div.appendChild(header);

  const body = document.createElement("div");
  body.className = "msg-content";
  body.innerHTML =
    renderMarkdown(m.content || "") +
    (m.interrupted ? renderMarkdown("\n\n*(Génération interrompue)*") : "");
  attachCodeCopyHandlers(body);
  div.appendChild(body);

  if (m.steps && m.steps.length > 0) {
    div.appendChild(buildStepsDetails(m.steps));
  }

  const usageEl = document.createElement("div");
  usageEl.className = "msg-usage";
  usageEl.textContent = buildUsageText(m.usage);
  usageEl.classList.toggle("hidden", !m.usage);
  div.appendChild(usageEl);

  return { div, body, usageEl };
}

function createUserMessageElement(m, idx) {
  const div = document.createElement("div");
  div.className = "msg user";

  const text = document.createElement("div");
  text.textContent = m.content || (m.attachments?.length ? "(fichiers joints)" : "");
  div.appendChild(text);

  const atts = m.attachments || [];
  const images = atts.filter((a) => a.kind === "image");
  const files = atts.filter((a) => a.kind !== "image");

  if (images.length > 0) {
    const gallery = document.createElement("div");
    gallery.className = "msg-images";
    images.forEach((a) => {
      const src = a.url || a.previewUrl;
      if (!src) return;
      const link = document.createElement("a");
      link.className = "msg-image-link";
      link.href = src;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.title = a.name || "Image jointe";
      const img = document.createElement("img");
      img.className = "msg-image";
      img.src = src;
      img.alt = a.name || "Image jointe";
      img.loading = "lazy";
      link.appendChild(img);
      gallery.appendChild(link);
    });
    if (gallery.childElementCount > 0) div.appendChild(gallery);
  }

  if (files.length > 0) {
    const fileBox = document.createElement("div");
    fileBox.className = "msg-files";
    files.forEach((a) => {
      const chip = document.createElement("span");
      chip.className = "msg-file";
      chip.textContent = a.name + (a.truncated ? " (tronqué)" : "");
      fileBox.appendChild(chip);
    });
    div.appendChild(fileBox);
  }

  const branches = Array.isArray(m.branches) ? m.branches : [];
  if (branches.length > 1) {
    const conv = getActiveConversation();
    if (conv) {
      const activeBranch = clampIndex(m.active_branch, branches.length);
      const nav = buildVariantSwitcher(
        branches.length,
        activeBranch,
        (target) => switchMessageVariant(conv.id, idx, target),
        "branche"
      );
      nav.classList.add("branch-nav");
      div.appendChild(nav);
    }
  }

  if (!state.busy) {
    const actions = document.createElement("div");
    actions.className = "msg-actions";
    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "msg-action-btn";
    editBtn.textContent = "Modifier";
    editBtn.title = "Modifier ce message et refaire la suite (l'ancienne version reste disponible)";
    editBtn.onclick = () => startEditMessage(idx, div, m);
    actions.appendChild(editBtn);
    div.appendChild(actions);
  }
  return div;
}

function startEditMessage(idx, div, m) {
  div.innerHTML = "";
  div.classList.add("msg-edit");
  const ta = document.createElement("textarea");
  ta.value = m.content || "";
  ta.rows = Math.min(8, Math.max(2, ta.value.split("\n").length));
  const actions = document.createElement("div");
  actions.className = "row-actions";
  const send = document.createElement("button");
  send.type = "button";
  send.className = "btn-primary";
  send.textContent = "Envoyer";
  send.onclick = () => sendMessage(ta.value, null, { editIndex: idx });
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "btn-secondary";
  cancel.textContent = "Annuler";
  cancel.onclick = () => renderMessages();
  const note = document.createElement("div");
  note.className = "item-sub";
  note.style.color = "inherit";
  note.textContent = "Les messages qui suivent seront remplacés par une nouvelle réponse.";
  actions.append(cancel, send);
  div.append(ta, note, actions);
  ta.focus();
}

function buildWelcomeElement() {
  const wrap = document.createElement("div");
  wrap.className = "welcome";
  wrap.innerHTML = `
    <div class="welcome-hero">
      <img class="welcome-mark" src="/static/icon.png" alt="" width="48" height="48" />
      <h2>Bienvenue dans Baub LLM</h2>
      <p>Vos modèles d'IA sur ce PC ou sur un serveur, avec agent et plugins. Choisissez un modèle ci-dessus et posez votre question.</p>
    </div>
    <div class="welcome-grid">
      <div class="welcome-card">
        <span class="welcome-card-icon"><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/></svg></span>
        <strong>IA locale</strong>
        <p>Ollama, LM Studio ou fichiers GGUF : vos échanges restent sur ce PC.</p>
      </div>
      <div class="welcome-card">
        <span class="welcome-card-icon"><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/></svg></span>
        <strong>Serveur distant</strong>
        <p>Connectez une API compatible OpenAI : OpenAI, Groq, vLLM, etc.</p>
      </div>
      <div class="welcome-card">
        <span class="welcome-card-icon"><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg></span>
        <strong>Agent &amp; plugins</strong>
        <p>Notes, fichiers, documents et recherche web, avec confirmation des actions sensibles.</p>
      </div>
    </div>
    <div class="welcome-foot">
      <button type="button" class="btn-secondary" data-goto="models">Configurer un modèle</button>
      <button type="button" class="btn-ghost" data-goto="settings">Ouvrir les réglages</button>
    </div>
    <p class="welcome-tip">
      <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
      Joignez un PDF, un document ou une image avec le trombone, ou lancez une tâche rapide via le menu ⋯ en haut à droite.
      Astuce : Ctrl+K recherche dans les discussions, Ctrl+N en ouvre une nouvelle.
    </p>
  `;
  wrap.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.goto));
  });
  return wrap;
}

function buildContextSummaryElement(summary) {
  const details = document.createElement("details");
  details.className = "context-summary";

  const summaryEl = document.createElement("summary");
  const title = document.createElement("span");
  title.className = "context-summary-title";
  title.textContent = "Contexte compacté";
  summaryEl.appendChild(title);

  const covered = Number(summary.covered) || 0;
  const metaParts = [];
  if (covered > 0) {
    metaParts.push(`${covered} message${covered > 1 ? "s" : ""} résumé${covered > 1 ? "s" : ""}`);
  }
  if (summary.model_name) metaParts.push(summary.model_name);
  if (metaParts.length) {
    const meta = document.createElement("span");
    meta.className = "context-summary-meta";
    meta.textContent = metaParts.join(" · ");
    summaryEl.appendChild(meta);
  }

  const body = document.createElement("div");
  body.className = "context-summary-body msg-content";
  body.innerHTML = renderMarkdown(summary.text || "");
  attachCodeCopyHandlers(body);

  details.append(summaryEl, body);
  return details;
}

function renderMessages() {
  const box = document.getElementById("messages");
  box.innerHTML = "";
  const conv = getActiveConversation();
  updateTokenBadge();
  renderContextMeter();

  if (!conv || !conv.messages || conv.messages.length === 0) {
    box.appendChild(buildWelcomeElement());
    return;
  }

  if ((state.config || {}).auto_summary_enabled !== false && conv.context_summary?.text) {
    box.appendChild(buildContextSummaryElement(conv.context_summary));
  }

  const lastIdx = conv.messages.length - 1;
  conv.messages.forEach((m, idx) => {
    if (m.role === "user") {
      box.appendChild(createUserMessageElement(m, idx));
    } else {
      const canRegenerate =
        idx === lastIdx && idx > 0 && !m.local && !state.busy && conv.messages[idx - 1].role === "user";
      const { div } = createAssistantMessageElement(m, {
        canRegenerate,
        messageIndex: idx,
        conversationId: conv.id,
      });
      box.appendChild(div);
    }
  });

  box.scrollTop = box.scrollHeight;
}

function renderModelsView() {
  const container = document.getElementById("models-list");
  container.innerHTML = "";

  state.models.forEach((m) => {
    const box = document.createElement("div");
    box.className = "item-box";

    const top = document.createElement("div");
    top.className = "item-top";

    const title = document.createElement("strong");
    title.textContent = m.name;

    const badge = document.createElement("span");
    badge.className = `badge ${m.location === "server" ? "server" : "local"}`;
    badge.textContent = m.location === "server" ? "Serveur" : "Local";

    top.append(title, badge);

    const sub = document.createElement("div");
    sub.className = "item-sub";
    const keyInfo = m.has_api_key ? ` • clé: ${m.api_key_masked || "enregistrée"}` : "";
    sub.textContent = `${m.provider} • modèle: ${m.model_name || "-"}${
      m.base_url ? " • " + m.base_url : ""
    }${keyInfo}`;

    const actions = document.createElement("div");
    actions.className = "row-actions";

    const useBtn = document.createElement("button");
    useBtn.className = "btn-small";
    useBtn.textContent = state.config.active_model_id === m.id ? "✓ Actif" : "Utiliser";
    useBtn.onclick = async () => {
      try {
        const res = await api("/api/config", {
          method: "POST",
          body: JSON.stringify({ active_model_id: m.id }),
        });
        state.config = res.config;
        renderModelSelect();
        renderModelsView();
        renderContextMeter();
      } catch (err) {
        showToast(err.message, true);
      }
    };

    const editBtn = document.createElement("button");
    editBtn.className = "btn-small";
    editBtn.textContent = "Modifier";
    editBtn.onclick = () => fillModelForm(m);

    const delBtn = document.createElement("button");
    delBtn.className = "btn-small btn-danger";
    delBtn.textContent = "Supprimer";
    delBtn.onclick = async () => {
      try {
        const res = await api(`/api/models/${m.id}`, { method: "DELETE" });
        state.models = res.models;
        state.config = res.config;
        renderModelSelect();
        renderModelsView();
        refreshLocalFiles();
      } catch (err) {
        showToast(err.message, true);
      }
    };

    actions.append(useBtn, editBtn, delBtn);
    box.append(top, sub, actions);
    container.appendChild(box);
  });
}

function fillModelForm(m = {}) {
  document.getElementById("m-id").value = m.id || "";
  document.getElementById("m-name").value = m.name || "";
  document.getElementById("m-provider").value = m.provider || "ollama";
  document.getElementById("m-location").value = m.location || "local";
  document.getElementById("m-url").value = m.base_url || "";
  document.getElementById("m-model-name").value = m.model_name || "";
  document.getElementById("m-api-key").value = "";
  document.getElementById("m-desc").value = m.description || "";

  const keyHint = document.getElementById("m-api-key-hint");
  const clearRow = document.getElementById("m-clear-key-row");
  const clearCb = document.getElementById("m-clear-key");
  clearCb.checked = false;

  if (m.has_api_key) {
    keyHint.textContent = `Clé enregistrée (${m.api_key_masked || "masquée"}). Laissez vide pour la conserver.`;
    keyHint.classList.remove("hidden");
    clearRow.classList.remove("hidden");
  } else {
    keyHint.textContent = "";
    keyHint.classList.add("hidden");
    clearRow.classList.add("hidden");
  }
  updateModelDetectAssist();
  clearDetectedModels();
}

function clearDetectedModels() {
  const listEl = document.getElementById("detected-models-list");
  listEl.classList.add("hidden", "error");
  listEl.classList.remove("status-box");
  listEl.innerHTML = "";
}

function updateModelDetectAssist() {
  const provider = document.getElementById("m-provider").value;
  const supported = provider === "ollama" || provider === "openai_compatible";
  document.getElementById("model-detect-assist").classList.toggle("hidden", !supported);
}

function renderDetectedModels(models, provider) {
  const listEl = document.getElementById("detected-models-list");
  listEl.innerHTML = "";
  listEl.classList.remove("hidden", "error", "status-box");
  if (!models || models.length === 0) {
    const emptyTxt =
      provider === "ollama"
        ? "Aucun modèle trouvé dans Ollama. Installez-en un avec : ollama pull llama3.2"
        : "Aucun modèle listé par le serveur (vérifiez l'URL, la clé API et que le serveur est lancé).";
    showStatus(listEl, emptyTxt, true);
    listEl.classList.add("status-box");
    return;
  }
  const hint = document.createElement("div");
  hint.className = "field-hint";
  hint.textContent = `${models.length} modèle(s) détecté(s) — cliquez sur un modèle pour renseigner son nom :`;
  listEl.appendChild(hint);
  models.forEach((m) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "item-box ollama-model-btn";
    const metaParts =
      provider === "ollama"
        ? [m.parameter_size, m.quantization, m.size_bytes ? formatBytes(m.size_bytes) : ""]
        : [m.owner || ""];
    const meta = metaParts.filter(Boolean).join(" • ");
    btn.textContent = meta ? `${m.name} (${meta})` : m.name;
    btn.onclick = () => {
      document.getElementById("m-model-name").value = m.name;
      const nameInput = document.getElementById("m-name");
      if (!nameInput.value.trim()) {
        nameInput.value = provider === "ollama" ? `Ollama ${m.name}` : m.name;
      }
      listEl.querySelectorAll(".ollama-model-btn").forEach((b) => b.classList.remove("selected"));
      btn.classList.add("selected");
      showToast(`Modèle sélectionné : ${m.name}`);
    };
    listEl.appendChild(btn);
  });
}

/* --- Model Downloader (Hugging Face / GitHub) --- */
function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return "taille inconnue";
  if (bytes < 1024) return `${bytes} o`;
  const units = ["Ko", "Mo", "Go", "To"];
  let val = bytes / 1024;
  let u = 0;
  while (val >= 1024 && u < units.length - 1) {
    val /= 1024;
    u++;
  }
  return `${val.toFixed(1)} ${units[u]}`;
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

/* --- Compatibility check (before downloading a model) --- */
const COMPAT_LABELS = {
  ok: "Compatible avec ce PC",
  warn: "Compatible avec réserves",
  bad: "Ne fonctionnera probablement pas sur ce PC",
  info: "Vérification partielle",
};
const COMPAT_QUICK_LABELS = {
  ok: "Taille compatible avec ce PC",
  warn: "Taille limite pour ce PC",
  bad: "Taille trop importante pour ce PC",
  info: "Taille non vérifiée",
};

function renderSystemInfo() {
  const el = document.getElementById("dl-system-info");
  if (!el) return;
  const s = state.systemInfo;
  if (!s) {
    el.classList.add("hidden");
    return;
  }
  const parts = [];
  if (s.ram_total_bytes) {
    const avail = s.ram_available_bytes ? ` (${formatBytes(s.ram_available_bytes)} libres)` : "";
    parts.push(`${formatBytes(s.ram_total_bytes)} de RAM${avail}`);
  }
  if (s.disk_free_bytes) parts.push(`${formatBytes(s.disk_free_bytes)} libres sur le disque`);
  if (s.cpu_count) parts.push(`${s.cpu_count} cœurs CPU`);
  (s.gpus || []).forEach((gpu) => {
    if (!gpu || !gpu.name) return;
    const mem = gpu.vram_bytes ? ` (${formatBytes(gpu.vram_bytes)} de mémoire GPU)` : "";
    parts.push(`GPU : ${gpu.name}${mem}`);
  });
  if (s.gguf_ready) {
    const version = s.llama_cpp_version ? ` ${s.llama_cpp_version}` : "";
    const accel = s.gpu_offload_supported ? " (accélération GPU disponible)" : " (sans accélération GPU)";
    parts.push(`Moteur GGUF intégré : llama-cpp-python${version}${accel}`);
  } else {
    parts.push("Moteur GGUF intégré : non installé (Ollama / LM Studio / llama-server possibles)");
  }
  el.textContent = `Ce PC : ${parts.join(" • ")}`;
  el.classList.remove("hidden");
}

async function refreshSystemInfo() {
  try {
    state.systemInfo = await api("/api/system/info");
  } catch {
    return;
  }
  renderSystemInfo();
}

function renderCompatReport(container, res) {
  container.classList.remove("hidden", "error");
  container.innerHTML = "";
  const head = document.createElement("div");
  head.className = `compat-head ${res.level}`;
  head.textContent = COMPAT_LABELS[res.level] || "Résultat";
  container.appendChild(head);
  if (res.model && res.model.summary) {
    const summary = document.createElement("div");
    summary.className = "compat-summary";
    summary.textContent = res.model.summary;
    container.appendChild(summary);
  }
  (res.checks || []).forEach((c) => {
    const line = document.createElement("div");
    line.className = `compat-check ${c.level}`;
    line.textContent = c.text;
    container.appendChild(line);
  });
}

async function checkCompat(payload, container) {
  let report = container.classList.contains("compat-box")
    ? container
    : container.querySelector(":scope > .compat-box");
  if (!report) {
    report = document.createElement("div");
    report.className = "compat-box";
    container.appendChild(report);
  }
  report.classList.remove("hidden", "error");
  report.textContent = "Vérification de la compatibilité...";
  try {
    const res = await api("/api/models/compat", { method: "POST", body: JSON.stringify(payload) });
    if (res.system) {
      state.systemInfo = res.system;
      renderSystemInfo();
    }
    renderCompatReport(report, res);
  } catch (err) {
    report.textContent = `Erreur : ${err.message}`;
    report.classList.add("error");
  }
}

function renderIncompleteDownloads() {
  const section = document.getElementById("incomplete-downloads-section");
  const box = document.getElementById("incomplete-downloads-list");
  if (!section || !box) return;
  box.innerHTML = "";
  const items = state.incompleteDownloads || [];
  section.classList.toggle("hidden", items.length === 0);
  if (items.length === 0) return;

  items.forEach((d) => {
    const item = document.createElement("div");
    item.className = "item-box";

    const top = document.createElement("div");
    top.className = "item-top";
    const title = document.createElement("strong");
    title.textContent = d.filename;
    const badge = document.createElement("span");
    badge.className = "badge server";
    badge.textContent = "interrompu";
    top.append(title, badge);

    const sub = document.createElement("div");
    sub.className = "item-sub";
    const sizeTxt = formatBytes(d.size_bytes || 0);
    const totalTxt = d.total_bytes ? ` / ${formatBytes(d.total_bytes)}` : "";
    const pctTxt = d.total_bytes ? ` (${d.progress || 0}%)` : "";
    sub.textContent = `${d.source || "source"} • ${sizeTxt}${totalTxt}${pctTxt}`;

    item.append(top, sub);

    if (d.total_bytes) {
      const track = document.createElement("div");
      track.className = "progress-track";
      const fill = document.createElement("div");
      fill.className = "progress-fill";
      fill.style.width = `${d.progress || 0}%`;
      track.appendChild(fill);
      item.appendChild(track);
    }

    const actions = document.createElement("div");
    actions.className = "row-actions";

    const resumeBtn = document.createElement("button");
    resumeBtn.className = "btn-small";
    resumeBtn.textContent = "▶ Reprendre";
    resumeBtn.onclick = async () => {
      resumeBtn.disabled = true;
      try {
        const res = await api("/api/models/download", {
          method: "POST",
          body: JSON.stringify({ url: d.url, filename: d.filename, auto_register: d.auto_register }),
        });
        state.downloads = res.jobs;
        state.incompleteDownloads = res.incomplete || [];
        renderDownloadsSection();
        scheduleDownloadPolling();
        showToast(`Reprise du téléchargement : ${d.filename}`);
      } catch (err) {
        resumeBtn.disabled = false;
        showToast(err.message, true);
      }
    };
    actions.appendChild(resumeBtn);

    const delBtn = document.createElement("button");
    delBtn.className = "btn-small btn-danger";
    delBtn.textContent = "Supprimer";
    let confirmTimer = 0;
    delBtn.onclick = async () => {
      if (!confirmTimer) {
        showToast(
          `Cliquez à nouveau sur « Confirmer » pour supprimer le fichier partiel ${d.filename} (${formatBytes(d.size_bytes || 0)}).`
        );
        delBtn.textContent = "Confirmer";
        confirmTimer = setTimeout(() => {
          confirmTimer = 0;
          delBtn.textContent = "Supprimer";
        }, 5000);
        return;
      }
      clearTimeout(confirmTimer);
      confirmTimer = 0;
      try {
        const res = await api(`/api/models/incomplete-downloads/${encodeURIComponent(d.filename)}`, {
          method: "DELETE",
        });
        state.incompleteDownloads = res.incomplete || [];
        renderDownloadsSection();
        showToast(`Téléchargement incomplet supprimé : ${d.filename}`);
      } catch (err) {
        delBtn.textContent = "Supprimer";
        showToast(err.message, true);
      }
    };
    actions.appendChild(delBtn);

    item.appendChild(actions);
    box.appendChild(item);
  });
}

function renderDownloadsSection() {
  const jobsBox = document.getElementById("dl-jobs-list");
  const filesBox = document.getElementById("local-files-list");
  if (!jobsBox || !filesBox) return;
  renderIncompleteDownloads();

  jobsBox.innerHTML = "";
  if (!state.downloads || state.downloads.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.textContent = "Aucun téléchargement pour le moment.";
    jobsBox.appendChild(empty);
  } else {
    state.downloads.forEach((j) => {
      const box = document.createElement("div");
      box.className = "item-box";

      const top = document.createElement("div");
      top.className = "item-top";

      const title = document.createElement("strong");
      title.textContent = j.filename;

      const statusBadge = document.createElement("span");
      statusBadge.className = `badge ${j.status === "completed" ? "local" : "server"}`;
      statusBadge.textContent = j.status;

      top.append(title, statusBadge);

      const sub = document.createElement("div");
      sub.className = "item-sub";
      const downloadedTxt = formatBytes(j.downloaded_bytes || 0);
      const totalTxt = j.total_bytes ? ` / ${formatBytes(j.total_bytes)}` : "";
      const resumedTxt = j.resumed_from_bytes > 0 ? `reprise depuis ${formatBytes(j.resumed_from_bytes)} • ` : "";
      const speedTxt = j.status === "downloading" && j.speed_bps > 0 ? ` • ${formatBytes(j.speed_bps)}/s` : "";
      const etaTxt =
        j.status === "downloading" && j.speed_bps > 0 && j.eta_seconds !== null && j.eta_seconds !== undefined
          ? ` • reste ${formatDuration(j.eta_seconds)}`
          : "";
      sub.textContent = j.error
        ? `Erreur : ${j.error}`
        : `${j.source} • ${resumedTxt}${downloadedTxt}${totalTxt} (${j.progress || 0}%)${speedTxt}${etaTxt}`;
      if (j.error && j.status === "error") sub.style.color = "var(--danger)";

      box.append(top, sub);

      if (j.status === "downloading" || j.status === "queued") {
        const track = document.createElement("div");
        track.className = "progress-track";
        const fill = document.createElement("div");
        fill.className = "progress-fill";
        fill.style.width = `${j.progress || 0}%`;
        track.appendChild(fill);
        box.appendChild(track);

        const actions = document.createElement("div");
        actions.className = "row-actions";
        const cancelBtn = document.createElement("button");
        cancelBtn.className = "btn-small btn-danger";
        cancelBtn.textContent = "Annuler";
        cancelBtn.onclick = async () => {
          try {
            const res = await api(`/api/models/downloads/${j.id}/cancel`, { method: "POST" });
            state.downloads = res.jobs;
            state.incompleteDownloads = res.incomplete || [];
            renderDownloadsSection();
            setTimeout(refreshLocalFiles, 600);
          } catch (err) {
            showToast(err.message, true);
          }
        };
        actions.appendChild(cancelBtn);
        box.appendChild(actions);
      }

      jobsBox.appendChild(box);
    });
  }

  filesBox.innerHTML = "";
  if (!state.localFiles || state.localFiles.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.textContent = "Aucun fichier dans models_locaux/.";
    filesBox.appendChild(empty);
  } else {
    const totalBytes = state.localFiles.reduce((sum, f) => sum + (f.size_bytes || 0), 0);
    const summary = document.createElement("div");
    summary.className = "item-sub";
    const count = state.localFiles.length;
    summary.textContent = `${count} fichier${count > 1 ? "s" : ""} • ${formatBytes(totalBytes)} au total`;
    filesBox.appendChild(summary);

    state.localFiles.forEach((f) => {
      const box = document.createElement("div");
      box.className = "item-box";

      const top = document.createElement("div");
      top.className = "item-top";

      const title = document.createElement("strong");
      title.textContent = f.filename;

      const sizeSpan = document.createElement("small");
      sizeSpan.style.color = "var(--muted)";
      sizeSpan.textContent = formatBytes(f.size_bytes);

      top.append(title, sizeSpan);
      box.appendChild(top);

      if (f.is_gguf && (f.compat || f.configured_model || f.in_use)) {
        const compatLine = document.createElement("div");
        compatLine.className = "compat-line";
        if (f.compat) {
          const badge = document.createElement("span");
          badge.className = `compat-badge ${f.compat.level}`;
          badge.textContent = COMPAT_LABELS[f.compat.level] || "Résultat";
          const details = [f.compat.summary, ...(f.compat.issues || [])].filter(Boolean);
          if (details.length) badge.title = details.join("\n");
          compatLine.appendChild(badge);
        }
        if (f.configured_model) {
          const cfgBadge = document.createElement("span");
          cfgBadge.className = "badge server";
          cfgBadge.textContent = `Configuré : ${f.configured_model.name}`;
          compatLine.appendChild(cfgBadge);
        }
        if (f.in_use) {
          const memBadge = document.createElement("span");
          memBadge.className = "badge local";
          memBadge.textContent = "Chargé en mémoire";
          compatLine.appendChild(memBadge);
        }
        box.appendChild(compatLine);
      }

      const actions = document.createElement("div");
      actions.className = "row-actions";

      if (f.is_gguf) {
        const checkBtn = document.createElement("button");
        checkBtn.className = "btn-small";
        checkBtn.textContent = "Vérifier";
        checkBtn.title = "Vérifier la compatibilité de ce fichier avec ce PC et le moteur GGUF installé";
        checkBtn.onclick = () => checkCompat({ local_file: f.filename }, box);
        actions.appendChild(checkBtn);

        const useBtn = document.createElement("button");
        useBtn.className = "btn-small";
        useBtn.textContent = "Configurer en GGUF";
        useBtn.onclick = () => {
          fillModelForm({
            name: f.filename.replace(/\.gguf$/i, ""),
            provider: "local_gguf",
            location: "local",
            base_url: "",
            model_name: f.filename,
          });
          showToast("Formulaire pré-rempli : cliquez sur « Enregistrer » pour ajouter ce modèle.");
        };
        actions.appendChild(useBtn);
      }

      const delBtn = document.createElement("button");
      delBtn.className = "btn-small btn-danger";
      delBtn.textContent = "Supprimer";
      let confirmTimer = 0;
      delBtn.onclick = async () => {
        if (!confirmTimer) {
          const parts = [`Cliquez à nouveau sur « Confirmer » pour supprimer ${f.filename} (${formatBytes(f.size_bytes)}).`];
          if (f.configured_model) parts.push(`Il est utilisé par le modèle configuré « ${f.configured_model.name} ».`);
          if (f.in_use) parts.push("Il est actuellement chargé en mémoire : la suppression peut échouer.");
          showToast(parts.join(" "));
          delBtn.textContent = "Confirmer";
          confirmTimer = setTimeout(() => {
            confirmTimer = 0;
            delBtn.textContent = "Supprimer";
          }, 5000);
          return;
        }
        clearTimeout(confirmTimer);
        confirmTimer = 0;
        try {
          const res = await api(`/api/models/local-files/${encodeURIComponent(f.filename)}`, {
            method: "DELETE",
          });
          state.localFiles = res.local_files;
          renderDownloadsSection();
          showToast(`Fichier supprimé : ${f.filename}`);
        } catch (err) {
          delBtn.textContent = "Supprimer";
          showToast(err.message, true);
        }
      };
      actions.appendChild(delBtn);

      box.appendChild(actions);
      filesBox.appendChild(box);
    });
  }
}

async function refreshLocalFiles() {
  try {
    const res = await api("/api/models/downloads");
    state.downloads = res.jobs;
    state.incompleteDownloads = res.incomplete || [];
    state.localFiles = res.local_files;
    state.models = res.models;
    renderDownloadsSection();
  } catch {
    // liste rafraîchie au prochain passage
  }
}

function scheduleDownloadPolling() {
  const hasActive = (state.downloads || []).some(
    (j) => j.status === "queued" || j.status === "downloading"
  );
  if (!hasActive) {
    clearTimeout(downloadPollTimer);
    downloadPollTimer = null;
    return;
  }
  if (downloadPollTimer) return;
  downloadPollTimer = setTimeout(async () => {
    downloadPollTimer = null;
    try {
      const res = await api("/api/models/downloads");
      const prevModelsCount = state.models.length;
      state.downloads = res.jobs;
      state.incompleteDownloads = res.incomplete || [];
      state.localFiles = res.local_files;
      state.models = res.models;
      renderDownloadsSection();
      if (state.models.length !== prevModelsCount) {
        renderModelSelect();
        renderModelsView();
      }
      scheduleDownloadPolling();
    } catch {
      // retry gently if transient
      scheduleDownloadPolling();
    }
  }, 1000);
}

async function startModelDownload(url, filename = "") {
  const statusEl = document.getElementById("dl-status");
  const autoRegister = document.getElementById("dl-auto-register").checked;
  try {
    const res = await api("/api/models/download", {
      method: "POST",
      body: JSON.stringify({ url, filename, auto_register: autoRegister }),
    });
    state.downloads = res.jobs;
    state.incompleteDownloads = res.incomplete || [];
    renderDownloadsSection();
    scheduleDownloadPolling();
    showStatus(statusEl, `Téléchargement démarré : ${res.job.filename}`);
  } catch (err) {
    showStatus(statusEl, err.message, true);
  }
}

async function inspectSource(urlOrRepo) {
  const statusEl = document.getElementById("dl-status");
  const resultsEl = document.getElementById("dl-results");
  resultsEl.innerHTML = "";
  showStatus(statusEl, "Inspection des fichiers disponibles...");
  try {
    const res = await api(`/api/models/inspect?url=${encodeURIComponent(urlOrRepo)}`);
    if (!res.files || res.files.length === 0) {
      showStatus(statusEl, `Aucun fichier modèle trouvé dans ${res.repo}.`, true);
      return;
    }
    if (res.system) {
      state.systemInfo = res.system;
      renderSystemInfo();
    }
    showStatus(statusEl, `${res.files.length} fichier(s) trouvé(s) dans ${res.repo} (${res.source}).`);
    const boxes = [];
    res.files.forEach((f) => {
      const box = document.createElement("div");
      box.className = "item-box";

      const top = document.createElement("div");
      top.className = "item-top";

      const title = document.createElement("strong");
      title.textContent = f.name;

      const dlBtn = document.createElement("button");
      dlBtn.className = "btn-small";
      dlBtn.textContent = "Télécharger";
      dlBtn.onclick = () => startModelDownload(f.download_url, f.name);

      top.append(title, dlBtn);

      const sub = document.createElement("div");
      sub.className = "item-sub";
      const tagTxt = f.tag ? ` • release ${f.tag}` : "";
      sub.textContent = `${formatBytes(f.size_bytes)}${tagTxt}`;

      box.append(top, sub);

      if (f.quick_compat) {
        const compatLine = document.createElement("div");
        compatLine.className = "compat-line";
        const badge = document.createElement("span");
        badge.className = `compat-badge ${f.quick_compat.level}`;
        badge.textContent = COMPAT_QUICK_LABELS[f.quick_compat.level] || COMPAT_QUICK_LABELS.info;
        compatLine.appendChild(badge);
        if (f.name.toLowerCase().endsWith(".gguf")) {
          const checkBtn = document.createElement("button");
          checkBtn.className = "btn-small";
          checkBtn.textContent = "Tester la compatibilité";
          checkBtn.onclick = () =>
            checkCompat({ url: f.download_url, filename: f.name, size_bytes: f.size_bytes ?? null }, box);
          compatLine.appendChild(checkBtn);
        }
        box.appendChild(compatLine);
      }

      resultsEl.appendChild(box);
      boxes.push({ box, file: f });
    });
    if (boxes.length === 1 && boxes[0].file.name.toLowerCase().endsWith(".gguf")) {
      const { box, file } = boxes[0];
      checkCompat({ url: file.download_url, filename: file.name, size_bytes: file.size_bytes ?? null }, box);
    }
  } catch (err) {
    showStatus(statusEl, err.message, true);
  }
}

function renderPluginsView() {
  const container = document.getElementById("plugins-list");
  container.innerHTML = "";

  state.plugins.forEach((p) => {
    const box = document.createElement("div");
    box.className = "item-box";

    const top = document.createElement("div");
    top.className = "item-top";

    const label = document.createElement("label");
    label.style.display = "flex";
    label.style.alignItems = "center";
    label.style.gap = "8px";
    label.style.cursor = "pointer";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = p.enabled;
    cb.disabled = Boolean(p.error);
    cb.onchange = async () => {
      const enabled = new Set(state.config.enabled_plugins || []);
      if (cb.checked) enabled.add(p.id);
      else enabled.delete(p.id);

      try {
        const res = await api("/api/config", {
          method: "POST",
          body: JSON.stringify({ enabled_plugins: Array.from(enabled) }),
        });
        state.config = res.config;
        state.plugins = res.plugins;
        renderPluginsView();
      } catch (err) {
        cb.checked = !cb.checked;
        showToast(err.message, true);
      }
    };

    const nameSpan = document.createElement("strong");
    nameSpan.textContent = `${p.name} (v${p.version})`;
    label.append(cb, nameSpan);

    const fileSpan = document.createElement("small");
    fileSpan.textContent = p.file;
    fileSpan.style.color = "var(--muted)";

    top.append(label, fileSpan);

    const desc = document.createElement("div");
    desc.className = "item-sub";
    desc.textContent = p.error ? `Erreur : ${p.error}` : p.description;
    if (p.error) desc.style.color = "var(--danger)";

    const permRow = document.createElement("div");
    permRow.className = "plugin-perm-row";
    const permLabel = document.createElement("label");
    const permId = `plugin-perm-${p.id}`;
    permLabel.htmlFor = permId;
    permLabel.textContent = "Permission du plugin";
    const permSelect = document.createElement("select");
    permSelect.id = permId;
    permSelect.disabled = Boolean(p.error);
    const configuredPluginPermission = (state.config.plugin_permissions || {})[p.id] || "";
    [
      ["", "Hériter du réglage global"],
      ["ask", "Demander (outils sensibles)"],
      ["allow", "Autoriser sans confirmation"],
      ["block", "Bloquer"],
    ].forEach(([value, text]) => {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = text;
      if (value === configuredPluginPermission) opt.selected = true;
      permSelect.appendChild(opt);
    });
    permSelect.onchange = async () => {
      const next = { ...(state.config.plugin_permissions || {}) };
      if (permSelect.value) next[p.id] = permSelect.value;
      else delete next[p.id];
      try {
        const res = await api("/api/config", {
          method: "POST",
          body: JSON.stringify({ plugin_permissions: next }),
        });
        state.config = res.config;
        state.plugins = res.plugins;
        renderPluginsView();
        showToast("Permission du plugin mise à jour.");
      } catch (err) {
        showToast(err.message, true);
        renderPluginsView();
      }
    };
    permRow.append(permLabel, permSelect);
    box.append(top, desc, permRow);

    if (p.tools && p.tools.length > 0) {
      const toolList = document.createElement("div");
      toolList.className = "tool-perm-list";
      const permissionText = { ask: "demander", allow: "autoriser", block: "bloquer" };
      p.tools.forEach((tool) => {
        const row = document.createElement("div");
        row.className = "tool-perm-row";
        const info = document.createElement("div");
        info.className = "tool-perm-info";
        const nameLine = document.createElement("div");
        nameLine.className = "tool-perm-name";
        const name = document.createElement("strong");
        name.textContent = tool.name;
        nameLine.appendChild(name);
        if (tool.dangerous) {
          const tag = document.createElement("span");
          tag.className = "tool-tag danger";
          tag.textContent = "sensible";
          tag.title = "Demande une confirmation selon la permission";
          nameLine.appendChild(tag);
        }
        if (tool.undoable) {
          const tag = document.createElement("span");
          tag.className = "tool-tag undo";
          tag.textContent = "annulable";
          tag.title = "Cette action peut être annulée depuis le journal";
          nameLine.appendChild(tag);
        }
        const toolDesc = document.createElement("div");
        toolDesc.className = "item-sub";
        toolDesc.textContent = tool.description || "Outil de l'agent";
        info.append(nameLine, toolDesc);

        const control = document.createElement("div");
        control.className = "tool-perm-control";
        const toolSelect = document.createElement("select");
        toolSelect.className = "tool-perm-select";
        toolSelect.setAttribute("aria-label", `Permission de l'outil ${tool.name}`);
        toolSelect.disabled = Boolean(p.error);
        [
          ["", "Hériter du plugin"],
          ["ask", "Demander"],
          ["allow", "Autoriser"],
          ["block", "Bloquer"],
        ].forEach(([value, text]) => {
          const opt = document.createElement("option");
          opt.value = value;
          opt.textContent = text;
          if (value === (tool.configured || "")) opt.selected = true;
          toolSelect.appendChild(opt);
        });
        toolSelect.onchange = async () => {
          const next = { ...(state.config.tool_permissions || {}) };
          if (toolSelect.value) next[tool.name] = toolSelect.value;
          else delete next[tool.name];
          try {
            const res = await api("/api/config", {
              method: "POST",
              body: JSON.stringify({ tool_permissions: next }),
            });
            state.config = res.config;
            state.plugins = res.plugins;
            renderPluginsView();
            showToast("Permission de l'outil mise à jour.");
          } catch (err) {
            showToast(err.message, true);
            renderPluginsView();
          }
        };
        const effective = document.createElement("small");
        effective.className = "tool-effective";
        effective.textContent = `Effectif : ${permissionText[tool.permission] || tool.permission || "?"}`;
        control.append(toolSelect, effective);
        row.append(info, control);
        toolList.appendChild(row);
      });
      box.appendChild(toolList);
    } else {
      const toolsDiv = document.createElement("div");
      toolsDiv.className = "item-sub";
      toolsDiv.textContent = "Aucun outil déclaré.";
      box.appendChild(toolsDiv);
    }

    container.appendChild(box);
  });
  renderJournal();
}

function journalStatusLabel(status) {
  return (
    {
      ok: "Réussie",
      error: "Erreur",
      refused: "Refusée",
      blocked: "Bloquée",
    }[status] || status || "Inconnue"
  );
}

function renderJournal() {
  const list = document.getElementById("journal-list");
  if (!list) return;
  list.innerHTML = "";
  const entries = state.journal || [];
  if (entries.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.textContent = "Aucune action de l'agent enregistrée pour le moment.";
    list.appendChild(empty);
    return;
  }
  entries.forEach((entry) => {
    const box = document.createElement("div");
    box.className = `item-box journal-entry ${entry.undone ? "undone" : ""}`;

    const top = document.createElement("div");
    top.className = "item-top journal-top";
    const titleWrap = document.createElement("div");
    titleWrap.className = "journal-title";
    const name = document.createElement("strong");
    name.textContent = entry.tool || "outil";
    const status = document.createElement("span");
    status.className = `journal-status status-${entry.status || "unknown"}`;
    status.textContent = journalStatusLabel(entry.status);
    titleWrap.append(name, status);
    if (entry.undoable && !entry.undone) {
      const undoBadge = document.createElement("span");
      undoBadge.className = "journal-badge undoable";
      undoBadge.textContent = "Annulable";
      titleWrap.appendChild(undoBadge);
    }
    if (entry.undone) {
      const undoneBadge = document.createElement("span");
      undoneBadge.className = "journal-badge undone";
      undoneBadge.textContent = "Annulée";
      titleWrap.appendChild(undoneBadge);
    }
    top.appendChild(titleWrap);

    if (entry.undoable && !entry.undone) {
      const undoBtn = document.createElement("button");
      undoBtn.type = "button";
      undoBtn.className = "btn-small btn-secondary journal-undo-btn";
      undoBtn.textContent = "Annuler cette action";
      undoBtn.onclick = () => undoJournalEntry(entry.id, undoBtn);
      top.appendChild(undoBtn);
    }

    const meta = document.createElement("div");
    meta.className = "item-sub";
    const stamp = entry.ts ? new Date(entry.ts).toLocaleString("fr-FR") : "?";
    meta.textContent = `${stamp}${entry.plugin_id ? ` · plugin ${entry.plugin_id}` : ""}`;

    box.append(top, meta);
    const args = entry.arguments && Object.keys(entry.arguments).length > 0 ? entry.arguments : null;
    if (args) {
      const argsLabel = document.createElement("div");
      argsLabel.className = "journal-label";
      argsLabel.textContent = "Arguments";
      const argsPre = document.createElement("pre");
      argsPre.className = "journal-pre";
      argsPre.textContent = JSON.stringify(args, null, 2);
      box.append(argsLabel, argsPre);
    }
    if (entry.result) {
      const resLabel = document.createElement("div");
      resLabel.className = "journal-label";
      resLabel.textContent = "Résultat";
      const resPre = document.createElement("pre");
      resPre.className = "journal-pre";
      resPre.textContent = entry.result;
      box.append(resLabel, resPre);
    }
    if (entry.undone && entry.undo_result) {
      const undoInfo = document.createElement("div");
      undoInfo.className = "item-sub journal-undo-result";
      undoInfo.textContent = `Annulation : ${entry.undo_result}`;
      box.appendChild(undoInfo);
    }
    list.appendChild(box);
  });
}

async function loadJournal() {
  try {
    const res = await api("/api/journal");
    state.journal = res.entries || [];
  } catch {
    state.journal = [];
  }
  renderJournal();
}

async function undoJournalEntry(entryId, button) {
  if (button) button.disabled = true;
  try {
    const res = await api(`/api/journal/${entryId}/undo`, { method: "POST" });
    state.journal = res.entries || [];
    renderJournal();
    showToast(`Action annulée : ${res.result || "restaurée"}`);
  } catch (err) {
    showToast(err.message, true);
    if (button) button.disabled = false;
  }
}

document.getElementById("journal-refresh-btn")?.addEventListener("click", loadJournal);
document.getElementById("journal-clear-btn")?.addEventListener("click", async () => {
  if (!window.confirm("Effacer tout le journal des actions de l'agent ?")) return;
  try {
    await api("/api/journal", { method: "DELETE" });
    state.journal = [];
    renderJournal();
    showToast("Journal effacé.");
  } catch (err) {
    showToast(err.message, true);
  }
});

function renderSettingsView() {
  document.getElementById("s-system-prompt").value = state.config.system_prompt || "";
  document.getElementById("s-temperature").value =
    state.config.temperature !== undefined ? state.config.temperature : 0.7;
  document.getElementById("s-max-steps").value = state.config.max_agent_steps || 6;
  document.getElementById("s-confirm-tools").checked = state.config.confirm_dangerous_tools !== false;
  document.getElementById("s-memory-enabled").checked = state.config.memory_enabled !== false;
  document.getElementById("s-auto-summary").checked = state.config.auto_summary_enabled !== false;
  document.getElementById("s-check-updates").checked = state.config.check_updates !== false;
  document.getElementById("s-gguf-ctx").value = state.config.gguf_context_size || 4096;
  document.getElementById("s-gguf-gpu-layers").value =
    state.config.gguf_gpu_layers !== undefined ? state.config.gguf_gpu_layers : -1;
  document.getElementById("s-voice-model").value = state.config.voice_model === "base" ? "base" : "small";
  document.getElementById("s-voice-language").value = ["fr", "en", "auto"].includes(state.config.voice_language)
    ? state.config.voice_language
    : "fr";
  renderVoiceSettingsStatus();
  syncAppearanceControls();

  const list = document.getElementById("tasks-manage-list");
  list.innerHTML = "";
  state.tasks.forEach((t) => {
    const box = document.createElement("div");
    box.className = "item-box";

    const top = document.createElement("div");
    top.className = "item-top";

    const title = document.createElement("strong");
    title.textContent = t.title;

    const del = document.createElement("button");
    del.className = "btn-small btn-danger";
    del.textContent = "Supprimer";
    del.onclick = async () => {
      try {
        const res = await api(`/api/tasks/${t.id}`, { method: "DELETE" });
        state.tasks = res.tasks;
        renderQuickTasks();
        renderSettingsView();
      } catch (err) {
        showToast(err.message, true);
      }
    };

    top.append(title, del);

    const sub = document.createElement("div");
    sub.className = "item-sub";
    sub.textContent = t.prompt;

    box.append(top, sub);
    list.appendChild(box);
  });
}

/* --- Profils de comportement --- */
function renderProfileSelect() {
  const sel = document.getElementById("profile-select");
  if (!sel) return;
  sel.innerHTML = "";
  (state.profiles || []).forEach((p) => {
    const o = document.createElement("option");
    o.value = p.id;
    o.textContent = p.name;
    sel.appendChild(o);
  });
  sel.value = state.config.active_profile_id || "default";
}

function renderProfilesList() {
  const list = document.getElementById("profiles-list");
  if (!list) return;
  list.innerHTML = "";
  const custom = (state.profiles || []).filter((p) => !p.builtin);
  const builtin = (state.profiles || []).filter((p) => p.builtin && p.id !== "default");
  const info = document.createElement("div");
  info.className = "item-sub";
  info.textContent = `Fournis : ${builtin.map((p) => p.name).join(", ")}`;
  list.appendChild(info);
  custom.forEach((p) => {
    const box = document.createElement("div");
    box.className = "item-box";
    const top = document.createElement("div");
    top.className = "item-top";
    const name = document.createElement("strong");
    name.textContent = p.name;
    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-small btn-danger";
    del.textContent = "Supprimer";
    del.onclick = async () => {
      try {
        const res = await api(`/api/profiles/${p.id}`, { method: "DELETE" });
        state.profiles = res.profiles;
        state.config = res.config;
        renderProfileSelect();
        renderProfilesList();
      } catch (err) {
        showToast(err.message, true);
      }
    };
    top.append(name, del);
    const sub = document.createElement("div");
    sub.className = "item-sub";
    sub.textContent = p.prompt.length > 160 ? `${p.prompt.slice(0, 160)}…` : p.prompt;
    box.append(top, sub);
    list.appendChild(box);
  });
}

document.getElementById("profile-select").addEventListener("change", async (e) => {
  try {
    const res = await api("/api/config", { method: "POST", body: JSON.stringify({ active_profile_id: e.target.value }) });
    state.config = res.config;
    closeTopbarMenu();
  } catch (err) {
    showToast(err.message, true);
    renderProfileSelect();
  }
});

document.getElementById("profile-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const res = await api("/api/profiles", {
      method: "POST",
      body: JSON.stringify({
        name: document.getElementById("prof-name").value,
        prompt: document.getElementById("prof-prompt").value,
      }),
    });
    state.profiles = res.profiles;
    state.config = res.config;
    document.getElementById("prof-name").value = "";
    document.getElementById("prof-prompt").value = "";
    renderProfileSelect();
    renderProfilesList();
  } catch (err) {
    showToast(err.message, true);
  }
});

/* --- Pièces jointes --- */
function formatFileSize(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} o`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} Ko`;
  return `${(n / (1024 * 1024)).toFixed(1).replace(".", ",")} Mo`;
}

function renderAttachChips() {
  const box = document.getElementById("attach-chips");
  box.innerHTML = "";
  state.pendingAttachments.forEach((a, i) => {
    const chip = document.createElement("span");
    chip.className = "attach-chip";
    const label = document.createElement("span");
    label.className = "attach-chip-label";
    if (a.kind === "image") {
      if (a.previewUrl) {
        const img = document.createElement("img");
        img.className = "attach-thumb";
        img.src = a.previewUrl;
        img.alt = a.name || "Image";
        label.appendChild(img);
      }
      label.appendChild(document.createTextNode(`${a.name} · ${formatFileSize(a.bytes)}`));
    } else {
      label.textContent = `${a.name} · ${formatNumber(a.chars)} car.`;
    }
    chip.appendChild(label);
    const rm = document.createElement("button");
    rm.type = "button";
    rm.title = "Retirer";
    rm.textContent = "✕";
    rm.onclick = () => {
      if (a.previewUrl) URL.revokeObjectURL(a.previewUrl);
      state.pendingAttachments.splice(i, 1);
      renderAttachChips();
    };
    chip.appendChild(rm);
    box.appendChild(chip);
  });
  box.classList.toggle("hidden", state.pendingAttachments.length === 0);
}

async function uploadFiles(files) {
  for (const file of files) {
    try {
      const res = await fetch(`/api/attachments?name=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `Erreur d'envoi (${res.status})`);
      if (data.kind === "image") data.previewUrl = URL.createObjectURL(file);
      state.pendingAttachments.push(data);
      renderAttachChips();
    } catch (err) {
      showToast(err.message, true);
    }
  }
}

document.getElementById("attach-btn").addEventListener("click", () => document.getElementById("file-input").click());
document.getElementById("file-input").addEventListener("change", (e) => {
  uploadFiles([...e.target.files]);
  e.target.value = "";
});
const chatView = document.getElementById("view-chat");
chatView.addEventListener("dragover", (e) => {
  e.preventDefault();
  chatView.classList.add("drop-active");
});
chatView.addEventListener("dragleave", () => chatView.classList.remove("drop-active"));
chatView.addEventListener("drop", (e) => {
  e.preventDefault();
  chatView.classList.remove("drop-active");
  if (e.dataTransfer?.files?.length) uploadFiles([...e.dataTransfer.files]);
});

/* --- Recherche et filtres dans les discussions --- */
document.getElementById("conv-search").addEventListener("input", renderConversations);
document.getElementById("conv-search").addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    e.target.value = "";
    renderConversations();
  }
});
document.getElementById("conv-filter-date")?.addEventListener("change", renderConversations);
document.getElementById("conv-filter-model")?.addEventListener("change", renderConversations);

/* --- Mémoire à long terme --- */
async function loadMemory() {
  try {
    const res = await api("/api/memory");
    state.memory = res.items || [];
  } catch {
    state.memory = [];
  }
  renderMemoryList();
}

function renderMemoryList() {
  const list = document.getElementById("memory-list");
  if (!list) return;
  list.innerHTML = "";
  const items = state.memory || [];
  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.textContent = "Aucun souvenir pour le moment.";
    list.appendChild(empty);
    return;
  }
  [...items].reverse().forEach((m) => {
    const box = document.createElement("div");
    box.className = "item-box";

    const top = document.createElement("div");
    top.className = "item-top";

    const text = document.createElement("span");
    text.textContent = m.text;

    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-small btn-danger";
    del.textContent = "Oublier";
    del.onclick = async () => {
      try {
        const res = await api(`/api/memory/${m.id}`, { method: "DELETE" });
        state.memory = res.items || [];
        renderMemoryList();
      } catch (err) {
        showToast(err.message, true);
      }
    };
    top.append(text, del);

    const sub = document.createElement("div");
    sub.className = "item-sub";
    sub.textContent = `${m.source === "agent" ? "Ajouté par l'agent" : "Ajouté par vous"} · ${(m.created_at || "").replace("T", " ")}`;

    box.append(top, sub);
    list.appendChild(box);
  });
}

document.getElementById("memory-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("mem-text");
  try {
    const res = await api("/api/memory", { method: "POST", body: JSON.stringify({ text: input.value }) });
    state.memory = res.items || [];
    renderMemoryList();
    input.value = "";
    if (!res.created) showToast("Ce souvenir existe déjà.");
  } catch (err) {
    showToast(err.message, true);
  }
});

/* --- Statistiques d'usage --- */
async function loadUsageStats() {
  try {
    state.usageStats = await api("/api/usage/stats");
  } catch {
    state.usageStats = null;
  }
  renderUsageStats();
}

function renderUsageStats() {
  const box = document.getElementById("usage-stats");
  if (!box) return;
  box.innerHTML = "";
  const stats = state.usageStats;
  if (!stats || !stats.totals || !stats.totals.requests) {
    const empty = document.createElement("div");
    empty.className = "empty-note";
    empty.textContent = "Aucune réponse enregistrée pour le moment.";
    box.appendChild(empty);
    return;
  }
  const t = stats.totals;
  const total = document.createElement("div");
  total.className = "item-box";
  const head = document.createElement("div");
  head.className = "item-top";
  const title = document.createElement("strong");
  title.textContent = `${formatNumber(t.requests)} réponse${t.requests > 1 ? "s" : ""} · ${formatNumber(t.total_tokens)} tokens`;
  head.appendChild(title);
  const sub = document.createElement("div");
  sub.className = "item-sub";
  const estimated = t.requests - t.exact_requests;
  sub.textContent =
    `↑ ${formatNumber(t.prompt_tokens)} envoyés · ↓ ${formatNumber(t.completion_tokens)} générés · ` +
    `${t.calls} appel${t.calls > 1 ? "s" : ""} au modèle · ${Number(t.elapsed_seconds || 0).toFixed(1).replace(".", ",")} s` +
    (estimated > 0 ? ` · ${estimated} estimation${estimated > 1 ? "s" : ""}` : "");
  total.append(head, sub);
  box.appendChild(total);

  (stats.by_model || []).forEach((m) => {
    const item = document.createElement("div");
    item.className = "item-box";
    const top = document.createElement("div");
    top.className = "item-top";
    const name = document.createElement("span");
    name.textContent = m.model_name || m.model_id;
    const value = document.createElement("strong");
    value.textContent = `${formatNumber(m.total_tokens)} tokens`;
    top.append(name, value);
    const detail = document.createElement("div");
    detail.className = "item-sub";
    detail.textContent =
      `${m.requests} réponse${m.requests > 1 ? "s" : ""} · ↑ ${formatNumber(m.prompt_tokens)} · ↓ ${formatNumber(m.completion_tokens)}` +
      (m.provider ? ` · ${m.provider}` : "");
    item.append(top, detail);
    box.appendChild(item);
  });
}

document.getElementById("usage-refresh-btn").addEventListener("click", loadUsageStats);
document.getElementById("usage-reset-btn").addEventListener("click", async () => {
  try {
    state.usageStats = await api("/api/usage/stats", { method: "DELETE" });
    renderUsageStats();
    showToast("Statistiques effacées.");
  } catch (err) {
    showToast(err.message, true);
  }
});

/* --- Chat Actions (with Streaming & Abort) --- */
async function sendMessage(overrideText = null, overrideAgent = null, opts = {}) {
  if (state.activeAbortController || state.busy) return;
  const isRegenerate = !!opts.regenerate;
  const isEdit = opts.editIndex !== undefined && opts.editIndex !== null;

  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");
  const box = document.getElementById("messages");
  const text = isRegenerate ? "" : (overrideText !== null ? overrideText : input.value).trim();
  const pending = isRegenerate ? [] : [...state.pendingAttachments];
  if (!isRegenerate && !text && pending.length === 0) return;

  const useAgent =
    overrideAgent !== null
      ? overrideAgent
      : document.getElementById("agent-toggle").checked;
  const modelId = document.getElementById("model-select").value;
  const modelObj = state.models.find((m) => m.id === modelId);
  const conv = getActiveConversation();
  const wasEmptyConversation = !!conv && (conv.messages || []).length === 0 && !isRegenerate;

  if (overrideText === null && !isRegenerate) input.value = "";
  state.busy = true;
  if (!isRegenerate) {
    state.pendingAttachments = [];
    renderAttachChips();
  }
  sendBtn.disabled = true;
  sendBtn.textContent = "En cours...";
  stopBtn.classList.remove("hidden");

  if (conv) {
    if (isRegenerate) {
      if (conv.messages.length && conv.messages[conv.messages.length - 1].role === "assistant") conv.messages.pop();
    } else {
      const kept = isEdit ? conv.messages[opts.editIndex]?.attachments || [] : [];
      if (isEdit) conv.messages.splice(opts.editIndex);
      conv.messages.push({
        role: "user",
        content: text,
        attachments: [
          ...kept,
          ...pending.map((a) => ({
            id: a.id,
            name: a.name,
            kind: a.kind,
            mime: a.mime,
            bytes: a.bytes,
            chars: a.chars,
            previewUrl: a.previewUrl,
          })),
        ],
      });
    }
    renderMessages();
  }

  // Create live streaming assistant bubble
  const liveMsg = {
    role: "assistant",
    content: "",
    steps: [],
    model_name: modelObj?.name || modelId,
  };
  const { div: liveDiv, body: liveBody, usageEl: liveUsageEl } = createAssistantMessageElement(liveMsg);
  const liveStartedAt = Date.now();
  liveBody.textContent = useAgent ? "Réflexion / exécution en cours..." : "...";
  const stepsHolder = document.createElement("div");
  liveDiv.insertBefore(stepsHolder, liveUsageEl);
  box.appendChild(liveDiv);
  box.scrollTop = box.scrollHeight;

  // Rendu Markdown limité à une fois par frame (au lieu d'un re-rendu complet par token)
  let pendingRender = null;
  const flushLiveRender = () => {
    pendingRender = null;
    const stickToBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    liveBody.innerHTML = renderMarkdown(liveMsg.content);
    attachCodeCopyHandlers(liveBody);
    const liveTokens = estimateTokens(liveMsg.content);
    const liveSeconds = (Date.now() - liveStartedAt) / 1000;
    liveUsageEl.textContent =
      `≈ ${formatNumber(liveTokens)} tokens` +
      (liveSeconds > 0.8 ? ` · ${(liveTokens / liveSeconds).toFixed(1).replace(".", ",")} tok/s` : "");
    liveUsageEl.classList.remove("hidden");
    if (stickToBottom) box.scrollTop = box.scrollHeight;
  };

  let pendingStep = null;
  const renderLiveSteps = () => {
    stepsHolder.innerHTML = "";
    const all = pendingStep ? [...liveMsg.steps, pendingStep] : [...liveMsg.steps];
    if (all.length === 0) return;
    stepsHolder.appendChild(buildStepsDetails(all, { open: true }));
    box.scrollTop = box.scrollHeight;
  };
  const controller = new AbortController();
  state.activeAbortController = controller;
  const runId =
    window.crypto && typeof window.crypto.randomUUID === "function"
      ? window.crypto.randomUUID()
      : `run-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  state.activeRunId = runId;
  state.cancelRequested = false;
  let interruptedPushed = false;
  const pushInterrupted = () => {
    if (interruptedPushed || !conv || (!liveMsg.content && liveMsg.steps.length === 0)) return;
    interruptedPushed = true;
    conv.messages.push({
      role: "assistant",
      content: liveMsg.content,
      steps: liveMsg.steps,
      model_name: liveMsg.model_name,
      interrupted: true,
      local: true,
    });
  };

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        conversation_id: conv ? conv.id : null,
        message: text,
        model_id: modelId,
        use_agent: useAgent,
        attachment_ids: pending.map((a) => a.id),
        regenerate: isRegenerate,
        edit_index: isEdit ? opts.editIndex : null,
        run_id: runId,
      }),
    });

    if (!res.ok) {
      let errDetail = `Erreur serveur (${res.status})`;
      try {
        const errJson = await res.json();
        errDetail = errJson.detail || errDetail;
      } catch {
        // ignore
      }
      throw new Error(errDetail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let completedConvId = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        let evt = null;
        try {
          evt = JSON.parse(line.slice(5).trim());
        } catch {
          continue;
        }

        if (evt.type === "init" && conv) {
          conv.id = evt.conversation_id;
          conv.title = evt.title;
          state.activeConvId = evt.conversation_id;
          if (evt.run_id) state.activeRunId = evt.run_id;
          renderConversations();
        } else if (evt.type === "step_start") {
          pendingStep = { tool: evt.tool, arguments: evt.arguments || {}, status: "running" };
          renderLiveSteps();
        } else if (evt.type === "step") {
          pendingStep = null;
          liveMsg.steps.push(evt.step);
          renderLiveSteps();
        } else if (evt.type === "confirm") {
          if (pendingStep) {
            pendingStep.status = "confirm";
            renderLiveSteps();
          }
          showConfirmCard(liveDiv, evt, box, (approved) => {
            if (!pendingStep) return;
            pendingStep.status = approved ? "running" : "refused";
            renderLiveSteps();
          });
        } else if (evt.type === "token") {
          liveMsg.content += evt.content || "";
          if (pendingRender === null) pendingRender = requestAnimationFrame(flushLiveRender);
        } else if (evt.type === "error") {
          throw new Error(evt.detail || "Erreur du fournisseur");
        } else if (evt.type === "done" && evt.conversation) {
          const idx = state.conversations.findIndex((c) => c.id === evt.conversation.id);
          if (idx >= 0) state.conversations[idx] = evt.conversation;
          else state.conversations.unshift(evt.conversation);
          state.activeConvId = evt.conversation.id;
          completedConvId = evt.conversation.id;
        }
      }
    }
    if (state.cancelRequested && !completedConvId) {
      pushInterrupted();
    }
    if (wasEmptyConversation && completedConvId) {
      autoTitleConversation(completedConvId, modelId);
    }
  } catch (err) {
    if (err.name === "AbortError") {
      pushInterrupted();
    } else if (state.cancelRequested) {
      pushInterrupted();
    } else if (conv) {
      conv.messages.push({ role: "assistant", content: `Erreur : ${err.message}`, local: true });
    }
  } finally {
    if (pendingRender !== null) cancelAnimationFrame(pendingRender);
    state.busy = false;
    state.activeAbortController = null;
    state.activeRunId = null;
    state.cancelRequested = false;
    sendBtn.disabled = false;
    sendBtn.textContent = "Envoyer";
    stopBtn.classList.add("hidden");
    renderConversations();
    renderMessages();
  }
}

async function autoTitleConversation(convId, modelId) {
  try {
    const res = await api(`/api/conversations/${convId}/auto-title`, {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    });
    if (!res.changed || !res.title) return;
    const target = state.conversations.find((c) => c.id === convId);
    if (target) {
      target.title = res.title;
      renderConversations();
    }
  } catch {
    // Titre automatique facultatif : en cas d'échec, le titre provisoire est conservé.
  }
}

document.getElementById("stop-btn").addEventListener("click", async () => {
  const controller = state.activeAbortController;
  const runId = state.activeRunId;
  state.cancelRequested = true;
  if (runId) {
    try {
      await fetch("/api/chat/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId }),
        keepalive: true,
      });
    } catch {
      // L'arrêt côté client reste appliqué même si l'API n'est pas joignable.
    }
  }
  if (controller) controller.abort();
});

document.getElementById("chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage();
});

document.getElementById("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

document.getElementById("model-select").addEventListener("change", async (e) => {
  try {
    const res = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ active_model_id: e.target.value }),
    });
    state.config = res.config;
    renderModelSelect();
    renderModelsView();
    renderContextMeter();
  } catch (err) {
    showToast(err.message, true);
  }
});

const topbarMenuBtn = document.getElementById("topbar-more-btn");
const topbarMenu = document.getElementById("topbar-menu");
let topbarMenuOpen = false;

function setTopbarMenu(open) {
  topbarMenuOpen = open;
  topbarMenu.classList.toggle("hidden", !open);
  topbarMenuBtn.classList.toggle("active", open);
  topbarMenuBtn.setAttribute("aria-expanded", open ? "true" : "false");
  topbarMenuBtn.title = open ? "Fermer les options" : "Plus d'options";
}

function closeTopbarMenu() {
  if (topbarMenuOpen) setTopbarMenu(false);
}

topbarMenuBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  if (contextPopoverOpen) setContextPopoverOpen(false);
  setTopbarMenu(!topbarMenuOpen);
});

document.getElementById("context-meter")?.addEventListener("click", (e) => {
  e.stopPropagation();
  closeTopbarMenu();
  setContextPopoverOpen(!contextPopoverOpen);
});

document.addEventListener("click", (e) => {
  if (!contextPopoverOpen) return;
  if (!e.target.closest(".context-meter-wrap")) setContextPopoverOpen(false);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && contextPopoverOpen) {
    setContextPopoverOpen(false);
    document.getElementById("context-meter")?.focus();
  }
});

document.addEventListener("click", (e) => {
  if (!topbarMenuOpen) return;
  if (!e.target.closest(".topbar-menu-wrap")) closeTopbarMenu();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && topbarMenuOpen) {
    closeTopbarMenu();
    topbarMenuBtn.focus();
  }
});

document.getElementById("agent-toggle").addEventListener("change", async (e) => {
  try {
    const res = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ agent_mode_default: e.target.checked }),
    });
    state.config = res.config;
  } catch (err) {
    e.target.checked = !e.target.checked;
    showToast(err.message, true);
  }
});

async function createNewConversation() {
  try {
    const res = await api("/api/conversations", { method: "POST" });
    state.conversations = res.conversations;
    state.activeConvId = res.conversation.id;
    state.showArchived = false;
    const search = document.getElementById("conv-search");
    if (search) search.value = "";
    const dateFilter = document.getElementById("conv-filter-date");
    if (dateFilter) dateFilter.value = "all";
    const modelFilter = document.getElementById("conv-filter-model");
    if (modelFilter) modelFilter.value = "all";
    renderConversations();
    renderMessages();
    const input = document.getElementById("chat-input");
    if (input) input.focus();
  } catch (err) {
    showToast(err.message, true);
  }
}

document.getElementById("new-chat-btn").addEventListener("click", createNewConversation);

document.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey) return;
  const key = (e.key || "").toLowerCase();
  if (key === "k") {
    e.preventDefault();
    const search = document.getElementById("conv-search");
    if (search) {
      search.focus();
      search.select();
    }
  } else if (key === "n") {
    e.preventDefault();
    createNewConversation();
  }
});

function exportActiveConversation(format) {
  closeTopbarMenu();
  const conv = getActiveConversation();
  if (!conv || !conv.id) {
    showToast("Aucune discussion à exporter.", true);
    return;
  }
  const base = `/api/conversations/${encodeURIComponent(conv.id)}/export?format=${encodeURIComponent(format)}`;
  if (format === "html") {
    const win = window.open(`${base}&inline=1&print=1`, "_blank");
    if (!win) showToast("Autorisez les fenêtres pop-up pour exporter en PDF.", true);
    return;
  }
  const link = document.createElement("a");
  link.href = base;
  link.download = "";
  document.body.appendChild(link);
  link.click();
  link.remove();
  showToast(format === "json" ? "Export JSON lancé." : "Export Markdown lancé.");
}

document.getElementById("export-chat-btn").addEventListener("click", () => exportActiveConversation("md"));
document.getElementById("export-pdf-btn").addEventListener("click", () => exportActiveConversation("html"));
document.getElementById("export-json-btn").addEventListener("click", () => exportActiveConversation("json"));

document.getElementById("theme-toggle-btn").addEventListener("click", () => {
  const nextTheme = resolveTheme(state.config.theme) === "dark" ? "light" : "dark";
  updateAppearance({ theme: nextTheme });
});

document.getElementById("appearance-card").addEventListener("change", (e) => {
  const t = e.target;
  if (!t || (!t.name && t.id !== "a-contrast")) return;
  const patch = {};
  if (t.name === "theme" && t.checked) patch.theme = t.value;
  else if (t.name === "accent" && t.checked) patch.theme_accent = t.value;
  else if (t.name === "variant" && t.checked) patch.theme_variant = t.value;
  else if (t.name === "density" && t.checked) patch.ui_density = t.value;
  else if (t.id === "a-contrast") patch.theme_high_contrast = t.checked;
  if (Object.keys(patch).length > 0) updateAppearance(patch);
});

document.getElementById("sidebar-toggle-btn").addEventListener("click", () => {
  const layout = document.querySelector(".layout");
  const collapsed = !(layout && layout.classList.contains("sidebar-collapsed"));
  applySidebarState(collapsed);
  try {
    localStorage.setItem(SIDEBAR_STORAGE_KEY, collapsed ? "1" : "0");
  } catch {
    // Préférence non mémorisée si le stockage local est indisponible.
  }
});

if (window.matchMedia) {
  const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
  const onSchemeChange = () => {
    if (state.config.theme === "system") applyTheme("system", state.config);
  };
  if (darkQuery.addEventListener) darkQuery.addEventListener("change", onSchemeChange);
  else if (darkQuery.addListener) darkQuery.addListener(onSchemeChange);
}

/* --- Models Form --- */
function readModelForm() {
  return {
    id: document.getElementById("m-id").value || null,
    name: document.getElementById("m-name").value,
    provider: document.getElementById("m-provider").value,
    location: document.getElementById("m-location").value,
    base_url: document.getElementById("m-url").value,
    model_name: document.getElementById("m-model-name").value,
    api_key: document.getElementById("m-api-key").value,
    clear_api_key: document.getElementById("m-clear-key").checked,
    description: document.getElementById("m-desc").value,
  };
}

document.getElementById("model-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = readModelForm();
  try {
    const res = await api("/api/models", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.models = res.models;
    fillModelForm({ provider: "ollama", location: "local", base_url: "http://localhost:11434" });
    renderModelSelect();
    renderModelsView();
    refreshLocalFiles();
    showToast("Modèle enregistré.");
  } catch (err) {
    showToast(err.message, true);
  }
});

document.getElementById("reset-model-btn").addEventListener("click", () => {
  fillModelForm({ provider: "ollama", location: "local", base_url: "http://localhost:11434" });
  document.getElementById("test-result").classList.add("hidden");
});

document.getElementById("test-model-btn").addEventListener("click", async () => {
  const box = document.getElementById("test-result");
  const payload = readModelForm();
  showStatus(box, "Test de connexion en cours...");
  try {
    const res = await api("/api/models/test", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const modelsText =
      res.available_models && res.available_models.length > 0
        ? ` Modèles détectés : ${res.available_models.join(", ")}`
        : "";
    showStatus(box, `${res.message}${modelsText}`, !res.ok);
    if (res.ok && !document.getElementById("m-model-name").value && res.available_models?.length) {
      document.getElementById("m-model-name").value = res.available_models[0];
    }
  } catch (err) {
    showStatus(box, err.message, true);
  }
});

document.getElementById("m-provider").addEventListener("change", () => {
  updateModelDetectAssist();
  clearDetectedModels();
});

document.getElementById("detect-models-btn").addEventListener("click", async () => {
  const listEl = document.getElementById("detected-models-list");
  const btn = document.getElementById("detect-models-btn");
  const provider = document.getElementById("m-provider").value;
  const payload = {
    id: document.getElementById("m-id").value || null,
    provider,
    base_url: document.getElementById("m-url").value.trim(),
    api_key: document.getElementById("m-api-key").value,
  };
  listEl.innerHTML = "";
  listEl.classList.remove("hidden", "error");
  listEl.classList.add("status-box");
  showStatus(listEl, "Recherche des modèles en cours...");
  btn.disabled = true;
  try {
    const res = await api("/api/models/detect", { method: "POST", body: JSON.stringify(payload) });
    renderDetectedModels(res.models, res.provider);
  } catch (err) {
    listEl.innerHTML = "";
    showStatus(listEl, err.message, true);
  } finally {
    btn.disabled = false;
  }
});

/* --- Model Download Controls --- */
document.getElementById("dl-search-hf-btn").addEventListener("click", async () => {
  const query = document.getElementById("dl-query-input").value.trim();
  const statusEl = document.getElementById("dl-status");
  const resultsEl = document.getElementById("dl-results");
  if (!query) {
    showStatus(statusEl, "Saisissez un mot-clé (ex: qwen, llama, mistral).", true);
    return;
  }
  resultsEl.innerHTML = "";
  showStatus(statusEl, "Recherche sur Hugging Face Hub...");
  try {
    const res = await api(`/api/models/search-hf?query=${encodeURIComponent(query)}`);
    if (!res.results || res.results.length === 0) {
      showStatus(statusEl, "Aucun dépôt GGUF trouvé sur Hugging Face pour cette recherche.", true);
      return;
    }
    showStatus(statusEl, `${res.results.length} dépôt(s) GGUF trouvé(s). Cliquez sur « Voir fichiers » pour choisir la version.`);
    res.results.forEach((r) => {
      const box = document.createElement("div");
      box.className = "item-box";

      const top = document.createElement("div");
      top.className = "item-top";

      const title = document.createElement("strong");
      title.textContent = r.id;

      const btn = document.createElement("button");
      btn.className = "btn-small";
      btn.textContent = "Voir fichiers";
      btn.onclick = () => {
        document.getElementById("dl-query-input").value = r.url;
        inspectSource(r.url);
      };

      top.append(title, btn);

      const sub = document.createElement("div");
      sub.className = "item-sub";
      sub.textContent = `${r.downloads} téléchargements · ${r.likes} j'aime`;

      box.append(top, sub);
      resultsEl.appendChild(box);
    });
  } catch (err) {
    showStatus(statusEl, err.message, true);
  }
});

document.getElementById("dl-inspect-btn").addEventListener("click", () => {
  const val = document.getElementById("dl-query-input").value.trim();
  inspectSource(val);
});

document.getElementById("dl-direct-btn").addEventListener("click", () => {
  const val = document.getElementById("dl-query-input").value.trim();
  startModelDownload(val);
});

document.getElementById("dl-check-btn").addEventListener("click", () => {
  const val = document.getElementById("dl-query-input").value.trim();
  const statusEl = document.getElementById("dl-status");
  const reportEl = document.getElementById("dl-compat-report");
  if (!val) {
    showStatus(statusEl, "Saisissez l'URL directe d'un fichier .gguf à vérifier.", true);
    return;
  }
  if (!val.split("?")[0].toLowerCase().endsWith(".gguf")) {
    showStatus(
      statusEl,
      "Indiquez l'URL directe d'un fichier .gguf, ou utilisez « Lister les fichiers » puis « Tester la compatibilité » sur la version souhaitée.",
      true
    );
    return;
  }
  statusEl.classList.add("hidden");
  checkCompat({ url: val }, reportEl);
});

/* --- Plugins --- */
document.getElementById("reload-plugins-btn").addEventListener("click", async () => {
  try {
    const res = await api("/api/plugins/reload", { method: "POST" });
    state.plugins = res.plugins;
    renderPluginsView();
    showToast("Plugins rechargés.");
  } catch (err) {
    showToast(err.message, true);
  }
});

document.getElementById("plugin-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msgBox = document.getElementById("plugin-create-msg");
  try {
    const res = await api("/api/plugins/create", {
      method: "POST",
      body: JSON.stringify({
        id: document.getElementById("p-id").value,
        name: document.getElementById("p-name").value,
        description: document.getElementById("p-desc").value,
        tool_name: document.getElementById("p-tool-name").value,
        tool_description: document.getElementById("p-tool-desc").value,
      }),
    });
    state.plugins = res.plugins;
    state.config = res.config;
    renderPluginsView();
    showStatus(msgBox, `Plugin créé dans ${res.file} et activé !`);
    e.target.reset();
  } catch (err) {
    showStatus(msgBox, err.message, true);
  }
});

/* --- Dictée vocale hors-ligne --- */
function applyVoiceStatus(status) {
  if (!status || typeof status !== "object") return;
  voiceStatus = status;
  if (voiceMode === "idle" && status.recording) voiceMode = "recording";
  if (voiceMode === "recording" && !status.recording) voiceMode = "idle";
  renderVoiceUI();
  scheduleVoicePoll();
}

async function refreshVoiceStatus() {
  try {
    const res = await api("/api/voice/status");
    applyVoiceStatus(res);
    return res;
  } catch {
    return voiceStatus;
  }
}

function scheduleVoicePoll() {
  const active = !!(voiceStatus && (voiceStatus.download?.active || voiceStatus.recording));
  if (!active) {
    if (voicePollTimer) {
      clearTimeout(voicePollTimer);
      voicePollTimer = null;
    }
    return;
  }
  if (voicePollTimer) return;
  voicePollTimer = setTimeout(async () => {
    voicePollTimer = null;
    const wasDownloading = !!voiceStatus?.download?.active;
    const dlModel = voiceStatus?.download?.model;
    const res = await api("/api/voice/status").catch(() => null);
    if (res) applyVoiceStatus(res);
    const dl = voiceStatus?.download || {};
    if (wasDownloading && !dl.active && dl.model === dlModel) {
      if (dl.error) {
        voiceErrorDismissed = false;
        voiceDownloadHidden = false;
        showToast(dl.error, true);
      } else {
        const entry = (voiceStatus?.models || []).find((m) => m.id === dlModel);
        if (entry && entry.ready) {
          voicePromptOpen = false;
          showToast(`Modèle de dictée « ${entry.label} » prêt.`);
        }
      }
      renderVoiceUI();
    }
    scheduleVoicePoll();
  }, 800);
}

function syncVoiceTimer() {
  const recording = voiceMode === "recording" || (voiceMode === "idle" && !!voiceStatus?.recording);
  if (recording) {
    if (!voiceRecordStartedAt) {
      voiceRecordStartedAt = Date.now() - (voiceStatus?.recording_elapsed || 0) * 1000;
    }
    if (!voiceTimer) {
      voiceTimer = setInterval(() => {
        if (voiceMode === "recording" || (voiceMode === "idle" && voiceStatus?.recording)) renderVoiceUI();
      }, 500);
    }
  } else {
    voiceRecordStartedAt = 0;
    if (voiceTimer) {
      clearInterval(voiceTimer);
      voiceTimer = null;
    }
  }
}

function renderVoiceBar() {
  const bar = document.getElementById("voice-bar");
  if (!bar) return;
  const dot = document.getElementById("voice-dot");
  const textEl = document.getElementById("voice-bar-text");
  const progress = document.getElementById("voice-progress");
  const fill = document.getElementById("voice-progress-fill");
  const dlBtn = document.getElementById("voice-download-btn");
  const cancelBtn = document.getElementById("voice-cancel-btn");
  const status = voiceStatus;
  const modelKey = status?.model || "small";
  const modelEntry = (status?.models || []).find((m) => m.id === modelKey);
  const label = modelEntry?.label || status?.model_label || "Small (précis)";
  const size = status?.model_size_bytes || modelEntry?.size_bytes || 0;
  const dl = status?.download || {};
  const recording = voiceMode === "recording" || (voiceMode === "idle" && !!status?.recording);
  const elapsed = recording
    ? voiceRecordStartedAt
      ? (Date.now() - voiceRecordStartedAt) / 1000
      : status?.recording_elapsed || 0
    : 0;

  dot.classList.add("hidden");
  dot.classList.remove("recording");
  progress.classList.add("hidden");
  dlBtn.classList.add("hidden");
  cancelBtn.classList.add("hidden");
  cancelBtn.textContent = "Annuler";
  let show = true;
  let showCancel = false;

  if (voiceMode === "starting") {
    textEl.textContent = "Démarrage du microphone…";
    dot.classList.remove("hidden");
  } else if (recording) {
    dot.classList.remove("hidden");
    dot.classList.add("recording");
    textEl.textContent = `Enregistrement en cours — ${formatDuration(elapsed)} · cliquez sur le micro pour arrêter`;
    showCancel = true;
  } else if (voiceMode === "transcribing") {
    textEl.textContent = "Transcription hors-ligne en cours…";
  } else if (voiceMode === "cancelling") {
    textEl.textContent = "Annulation de l'enregistrement…";
  } else if (dl.active && !voiceDownloadHidden) {
    const dlLabel = (status.models || []).find((m) => m.id === dl.model)?.label || dl.model || label;
    textEl.textContent = `Téléchargement du modèle « ${dlLabel} » : ${dl.progress || 0} % (${formatBytes(dl.downloaded_bytes || 0)} / ${formatBytes(dl.total_bytes || 0)})…`;
    progress.classList.remove("hidden");
    fill.style.width = `${Math.min(100, Math.max(0, dl.progress || 0))}%`;
    showCancel = true;
    cancelBtn.textContent = "Masquer";
  } else if (dl.error && !status?.model_ready && !voiceDownloadHidden && !voiceErrorDismissed) {
    textEl.textContent = dl.error;
    dlBtn.textContent = "Réessayer";
    dlBtn.classList.remove("hidden");
    showCancel = true;
    cancelBtn.textContent = "Fermer";
  } else if (voicePromptOpen && !status?.model_ready) {
    textEl.textContent = `Le modèle de dictée « ${label} » (${formatBytes(size)}) n'est pas encore téléchargé.`;
    dlBtn.textContent = `Télécharger (~${formatBytes(size)})`;
    dlBtn.classList.remove("hidden");
    showCancel = true;
    cancelBtn.textContent = "Fermer";
  } else {
    show = false;
  }

  if (!show) {
    bar.classList.add("hidden");
    textEl.textContent = "";
    return;
  }
  if (showCancel) cancelBtn.classList.remove("hidden");
  bar.classList.remove("hidden");
}

function renderVoiceSettingsStatus() {
  const statusEl = document.getElementById("voice-model-status");
  const btn = document.getElementById("voice-settings-download-btn");
  const prog = document.getElementById("voice-settings-progress");
  const fill = document.getElementById("voice-settings-progress-fill");
  if (!statusEl || !btn || !prog || !fill) return;
  const sel = document.getElementById("s-voice-model");
  const selected = sel && sel.value === "base" ? "base" : "small";
  const models = voiceStatus?.models || [];
  const entry = models.find((m) => m.id === selected);
  const label = entry?.label || (selected === "base" ? "Base (rapide)" : "Small (précis)");
  const size = entry?.size_bytes || (selected === "base" ? 59707625 : 190085487);
  const dl = voiceStatus?.download || {};
  const mic = voiceStatus?.microphone || {};

  statusEl.classList.remove("voice-error");
  prog.classList.add("hidden");
  btn.classList.add("hidden");
  if (!voiceStatus) {
    statusEl.textContent = "État de la dictée en cours de chargement…";
    return;
  }

  let isError = false;
  let text = "";
  if (!voiceStatus.engine_available) {
    text = "Moteur de dictée hors-ligne indisponible (paquet pywhispercpp manquant).";
    isError = true;
  } else if (!voiceStatus.audio_available) {
    text = "Module d'enregistrement audio indisponible (paquet sounddevice manquant).";
    isError = true;
  }
  if (dl.active) {
    const dlLabel = models.find((m) => m.id === dl.model)?.label || dl.model || label;
    text = `Téléchargement du modèle « ${dlLabel} » : ${dl.progress || 0} % (${formatBytes(dl.downloaded_bytes || 0)} / ${formatBytes(dl.total_bytes || 0)})…`;
    prog.classList.remove("hidden");
    fill.style.width = `${Math.min(100, Math.max(0, dl.progress || 0))}%`;
  } else if (dl.error && !entry?.ready) {
    text = dl.error;
    isError = true;
    btn.textContent = `Réessayer le téléchargement (~${formatBytes(size)})`;
    btn.classList.remove("hidden");
  } else if (entry?.ready) {
    const micText = mic.available
      ? ` Microphone : ${mic.name}.`
      : ` ${mic.error || "Aucun microphone détecté."}`;
    text = (text ? `${text} ` : "") + `Modèle « ${label} » téléchargé (${formatBytes(size)}).${micText}`;
    if (!mic.available) isError = true;
  } else {
    text = (text ? `${text} ` : "") + `Modèle « ${label} » non téléchargé (~${formatBytes(size)}).`;
    btn.textContent = `Télécharger le modèle (~${formatBytes(size)})`;
    btn.classList.remove("hidden");
  }
  if (isError) statusEl.classList.add("voice-error");
  statusEl.textContent = text;
}

function renderVoiceUI() {
  syncVoiceTimer();
  const btn = document.getElementById("voice-btn");
  if (!btn) return;
  const busy = voiceMode === "starting" || voiceMode === "transcribing" || voiceMode === "cancelling";
  const recording = voiceMode === "recording" || (voiceMode === "idle" && !!voiceStatus?.recording);
  btn.classList.toggle("recording", recording);
  btn.classList.toggle("busy", busy);
  btn.disabled = busy;
  btn.setAttribute("aria-pressed", recording ? "true" : "false");
  btn.title = recording
    ? "Arrêter la dictée et insérer le texte"
    : "Dicter un message (hors-ligne, cliquez pour parler puis arrêter)";
  renderVoiceBar();
  renderVoiceSettingsStatus();
}

function insertDictationText(text) {
  const input = document.getElementById("chat-input");
  if (!input) return;
  const clean = String(text || "").trim();
  if (!clean) return;
  const start = typeof input.selectionStart === "number" ? input.selectionStart : input.value.length;
  const end = typeof input.selectionEnd === "number" ? input.selectionEnd : input.value.length;
  const before = input.value.slice(0, start);
  const after = input.value.slice(end);
  const prefix = before && !/\s$/.test(before) ? " " : "";
  const suffix = after && !/^\s/.test(after) ? " " : "";
  const inserted = prefix + clean + suffix;
  input.value = before + inserted + after;
  const pos = (before + inserted).length;
  input.focus();
  input.setSelectionRange(pos, pos);
  input.dispatchEvent(new Event("input", { bubbles: true }));
}

async function startVoiceDownload(modelKey) {
  voiceErrorDismissed = false;
  voiceDownloadHidden = false;
  try {
    const res = await api("/api/voice/model/download", {
      method: "POST",
      body: JSON.stringify({ model: modelKey }),
    });
    voicePromptOpen = false;
    applyVoiceStatus(res);
    scheduleVoicePoll();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function stopVoice() {
  if (voiceMode !== "recording") return;
  voiceMode = "transcribing";
  renderVoiceUI();
  try {
    const res = await api("/api/voice/stop", { method: "POST" });
    voiceMode = "idle";
    applyVoiceStatus(res);
    if (res.text) {
      insertDictationText(res.text);
      showToast("Dictée insérée dans le message.");
    } else if (res.silent) {
      showToast("Aucune parole détectée. Réessayez en parlant plus près du micro.", true);
    } else {
      showToast("Aucune parole reconnue. Réessayez.", true);
    }
  } catch (err) {
    voiceMode = "idle";
    showToast(err.message, true);
    await refreshVoiceStatus();
    renderVoiceUI();
  }
}

async function cancelVoice() {
  if (voiceMode === "recording" || (voiceMode === "idle" && voiceStatus?.recording)) {
    voiceMode = "cancelling";
    renderVoiceUI();
    try {
      const res = await api("/api/voice/cancel", { method: "POST" });
      voiceMode = "idle";
      voicePromptOpen = false;
      applyVoiceStatus(res);
    } catch (err) {
      voiceMode = "idle";
      showToast(err.message, true);
      await refreshVoiceStatus();
      renderVoiceUI();
    }
    return;
  }
  voicePromptOpen = false;
  voiceErrorDismissed = true;
  renderVoiceUI();
}

async function toggleVoice() {
  if (voiceMode === "starting" || voiceMode === "transcribing" || voiceMode === "cancelling") return;
  if (voiceMode === "recording" || (voiceMode === "idle" && voiceStatus?.recording)) {
    await stopVoice();
    return;
  }
  voiceErrorDismissed = false;
  voiceDownloadHidden = false;
  if (!voiceStatus) await refreshVoiceStatus();
  if (voiceMode === "recording") {
    await stopVoice();
    return;
  }
  const status = voiceStatus;
  if (!status) {
    showToast("État de la dictée indisponible.", true);
    return;
  }
  if (!status.engine_available) {
    showToast("Le moteur de dictée vocale n'est pas installé sur ce PC.", true);
    return;
  }
  if (!status.audio_available) {
    showToast("Le module d'enregistrement audio n'est pas installé sur ce PC.", true);
    return;
  }
  if (!status.microphone?.available) {
    showToast(status.microphone?.error || "Aucun microphone détecté sur ce PC.", true);
    return;
  }
  if (!status.model_ready) {
    voicePromptOpen = true;
    renderVoiceUI();
    return;
  }
  voiceMode = "starting";
  voicePromptOpen = false;
  renderVoiceUI();
  try {
    const res = await api("/api/voice/start", { method: "POST" });
    voiceMode = res.recording ? "recording" : "idle";
    if (voiceMode === "recording") {
      voiceRecordStartedAt = Date.now() - (res.recording_elapsed || 0) * 1000;
    }
    applyVoiceStatus(res);
    scheduleVoicePoll();
  } catch (err) {
    voiceMode = "idle";
    showToast(err.message, true);
    await refreshVoiceStatus();
    renderVoiceUI();
  }
}

document.getElementById("voice-btn").addEventListener("click", toggleVoice);
document.getElementById("voice-cancel-btn").addEventListener("click", () => {
  if (voiceMode === "recording" || (voiceMode === "idle" && voiceStatus?.recording)) {
    cancelVoice();
    return;
  }
  if (voiceStatus?.download?.active && !voiceDownloadHidden) {
    voiceDownloadHidden = true;
    renderVoiceUI();
    return;
  }
  voicePromptOpen = false;
  voiceErrorDismissed = true;
  renderVoiceUI();
});
document.getElementById("voice-download-btn").addEventListener("click", () => {
  startVoiceDownload(voiceStatus?.model || "small");
});
document.getElementById("voice-settings-download-btn").addEventListener("click", () => {
  const sel = document.getElementById("s-voice-model");
  startVoiceDownload(sel && sel.value === "base" ? "base" : "small");
});
document.getElementById("s-voice-model").addEventListener("change", renderVoiceSettingsStatus);
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (voiceMode === "recording" || (voiceMode === "idle" && voiceStatus?.recording)) {
    e.preventDefault();
    cancelVoice();
  } else if (voicePromptOpen || (!voiceErrorDismissed && voiceStatus?.download?.error)) {
    voicePromptOpen = false;
    voiceErrorDismissed = true;
    renderVoiceUI();
  }
});

/* --- Settings & Tasks --- */
document.getElementById("settings-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msgBox = document.getElementById("settings-msg");
  try {
    const tempVal = Number(document.getElementById("s-temperature").value);
    const gpuLayersVal = Number(document.getElementById("s-gguf-gpu-layers").value);
    const res = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({
        system_prompt: document.getElementById("s-system-prompt").value,
        temperature: Number.isNaN(tempVal) ? 0.7 : tempVal,
        max_agent_steps: Number(document.getElementById("s-max-steps").value) || 6,
        confirm_dangerous_tools: document.getElementById("s-confirm-tools").checked,
        memory_enabled: document.getElementById("s-memory-enabled").checked,
        auto_summary_enabled: document.getElementById("s-auto-summary").checked,
        check_updates: document.getElementById("s-check-updates").checked,
        gguf_context_size: Number(document.getElementById("s-gguf-ctx").value) || 4096,
        gguf_gpu_layers: Number.isFinite(gpuLayersVal) ? gpuLayersVal : -1,
        voice_model: document.getElementById("s-voice-model").value,
        voice_language: document.getElementById("s-voice-language").value,
      }),
    });
    state.config = res.config;
    if (res.plugins) state.plugins = res.plugins;
    renderPluginsView();
    renderMessages();
    await refreshVoiceStatus();
    showStatus(msgBox, "Réglages sauvegardés.");
  } catch (err) {
    showStatus(msgBox, err.message, true);
  }
});

document.getElementById("task-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const res = await api("/api/tasks", {
      method: "POST",
      body: JSON.stringify({
        title: document.getElementById("t-title").value,
        prompt: document.getElementById("t-prompt").value,
        use_agent: document.getElementById("t-use-agent").checked,
      }),
    });
    state.tasks = res.tasks;
    e.target.reset();
    document.getElementById("t-use-agent").checked = true;
    renderQuickTasks();
    renderSettingsView();
  } catch (err) {
    showToast(err.message, true);
  }
});

/* --- Backup / restore --- */
let restoreConfirmTimer = 0;

document.getElementById("backup-export-btn").addEventListener("click", async () => {
  const statusEl = document.getElementById("backup-status");
  showStatus(statusEl, "Création de la sauvegarde...");
  try {
    const res = await api("/api/backup/export", { method: "POST" });
    showStatus(statusEl, `Sauvegarde créée : ${res.path} (${formatBytes(res.size_bytes)}). `);
    const link = document.createElement("a");
    link.href = `/api/backup/download/${encodeURIComponent(res.filename)}`;
    link.download = res.filename;
    link.textContent = "Télécharger le fichier";
    statusEl.appendChild(link);
  } catch (err) {
    showStatus(statusEl, err.message, true);
  }
});

document.getElementById("backup-restore-btn").addEventListener("click", async () => {
  const statusEl = document.getElementById("backup-status");
  const restoreBtn = document.getElementById("backup-restore-btn");
  const fileInput = document.getElementById("backup-restore-file");
  const file = fileInput.files && fileInput.files[0];
  if (!file) {
    showStatus(statusEl, "Choisissez d'abord un fichier de sauvegarde (.zip).", true);
    return;
  }
  if (!restoreConfirmTimer) {
    restoreBtn.textContent = "Confirmer la restauration";
    restoreConfirmTimer = setTimeout(() => {
      restoreConfirmTimer = 0;
      restoreBtn.textContent = "Restaurer";
    }, 5000);
    showStatus(
      statusEl,
      `La restauration de « ${file.name} » remplacera les données actuelles (une sauvegarde de sécurité sera créée). Cliquez à nouveau pour confirmer.`
    );
    return;
  }
  clearTimeout(restoreConfirmTimer);
  restoreConfirmTimer = 0;
  restoreBtn.textContent = "Restaurer";
  showStatus(statusEl, "Restauration en cours...");
  try {
    const res = await fetch("/api/backup/restore", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: file,
    });
    let data = {};
    try {
      data = await res.json();
    } catch {
      data = {};
    }
    if (!res.ok) throw new Error(data.detail || `Erreur serveur (${res.status})`);
    fileInput.value = "";
    await init();
    const attachmentsTxt = data.attachments ? ` et ${data.attachments} pièce(s) jointe(s)` : "";
    showStatus(
      statusEl,
      `Sauvegarde restaurée : ${data.restored_files.join(", ")}${attachmentsTxt}. Copie de sécurité de l'ancien état : ${data.safety_backup}.`
    );
    showToast("Sauvegarde restaurée.");
  } catch (err) {
    showStatus(statusEl, err.message, true);
  }
});

/* --- Mise à jour --- */
async function checkForUpdates() {
  try {
    const res = await api("/api/update-check");
    if (!res.update_available || !res.latest_version) return;
    if (localStorage.getItem("baubDismissedUpdate") === res.latest_version) return;
    const url = String(res.download_url || "");
    if (!/^https:\/\//i.test(url)) return;
    const banner = document.getElementById("update-banner");
    banner.dataset.latestVersion = res.latest_version;
    document.getElementById("update-banner-text").textContent =
      `Version ${res.latest_version} disponible (installée : ${res.current_version}).`;
    document.getElementById("update-banner-link").href = url;
    banner.classList.remove("hidden");
  } catch {
    // Vérification facultative : silencieuse en cas d'échec.
  }
}

document.getElementById("update-banner-close").addEventListener("click", () => {
  const banner = document.getElementById("update-banner");
  banner.classList.add("hidden");
  const latest = banner.dataset.latestVersion || "";
  if (latest) localStorage.setItem("baubDismissedUpdate", latest);
});

/* --- Comparateur de modèles --- */
const compareState = {
  busy: false,
  keeping: false,
  controller: null,
  runId: null,
  message: "",
  conversationId: null,
  slots: {
    a: {
      content: "",
      steps: [],
      pendingStep: null,
      done: false,
      error: null,
      model_id: "",
      model_name: "",
      usage: null,
      renderPending: null,
    },
    b: {
      content: "",
      steps: [],
      pendingStep: null,
      done: false,
      error: null,
      model_id: "",
      model_name: "",
      usage: null,
      renderPending: null,
    },
  },
};

function makeCompareRunId() {
  return window.crypto && typeof window.crypto.randomUUID === "function"
    ? window.crypto.randomUUID()
    : `cmp-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function compareEl(slotKey, part) {
  return document.getElementById(`compare-${part}-${slotKey}`);
}

function compareColumn(slotKey) {
  return document.querySelector(`.compare-col[data-slot="${slotKey}"]`);
}

function compareModelName(modelId) {
  return state.models.find((m) => m.id === modelId)?.name || modelId || "Modèle";
}

function populateCompareModels() {
  const selA = document.getElementById("compare-model-a");
  const selB = document.getElementById("compare-model-b");
  if (!selA || !selB) return;
  const fill = (sel) => {
    sel.innerHTML = "";
    state.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `[${m.location === "server" ? "Serveur" : "Local"}] ${m.name}`;
      sel.appendChild(opt);
    });
  };
  fill(selA);
  fill(selB);
  const activeId = state.models.some((m) => m.id === state.config.active_model_id)
    ? state.config.active_model_id
    : state.models[0]?.id || "";
  selA.value = activeId;
  const other = state.models.find((m) => m.id !== activeId);
  selB.value = other ? other.id : activeId;
}

function setCompareStatus(slotKey, text, kind = "") {
  const el = compareEl(slotKey, "status");
  if (!el) return;
  el.textContent = text;
  el.className = `compare-status ${kind}`.trim();
}

function updateCompareControls() {
  const runBtn = document.getElementById("compare-run-btn");
  const stopBtn = document.getElementById("compare-stop-btn");
  if (!runBtn || !stopBtn) return;
  const locked = compareState.busy || compareState.keeping;
  runBtn.disabled = locked;
  runBtn.textContent = compareState.busy ? "Comparaison en cours..." : "Lancer la comparaison";
  stopBtn.classList.toggle("hidden", !compareState.busy);
  ["compare-model-a", "compare-model-b", "compare-input", "compare-agent-toggle"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = compareState.busy;
  });
}

function updateCompareKeepButtons() {
  ["a", "b"].forEach((slotKey) => {
    const btn = compareEl(slotKey, "keep");
    const slot = compareState.slots[slotKey];
    if (!btn) return;
    btn.disabled =
      compareState.keeping ||
      !slot.done ||
      Boolean(slot.error) ||
      !String(slot.content || "").trim();
  });
}

function resetCompareSlot(slotKey, modelId) {
  const slot = compareState.slots[slotKey];
  if (slot.renderPending !== null) {
    cancelAnimationFrame(slot.renderPending);
    slot.renderPending = null;
  }
  slot.content = "";
  slot.steps = [];
  slot.pendingStep = null;
  slot.done = false;
  slot.error = null;
  slot.model_id = modelId;
  slot.model_name = compareModelName(modelId);
  slot.usage = null;
  const title = compareEl(slotKey, "title");
  if (title) title.textContent = slot.model_name;
  setCompareStatus(slotKey, "En attente");
  const confirmHolder = compareEl(slotKey, "confirm");
  if (confirmHolder) confirmHolder.innerHTML = "";
  const stepsHolder = compareEl(slotKey, "steps");
  if (stepsHolder) {
    stepsHolder.innerHTML = "";
    stepsHolder.classList.add("hidden");
  }
  const content = compareEl(slotKey, "content");
  if (content) {
    content.innerHTML = "";
    const placeholder = document.createElement("p");
    placeholder.className = "compare-placeholder";
    placeholder.textContent = `La réponse de ${slot.model_name} apparaîtra ici.`;
    content.appendChild(placeholder);
  }
  const usage = compareEl(slotKey, "usage");
  if (usage) {
    usage.textContent = "";
    usage.classList.add("hidden");
  }
  const column = compareColumn(slotKey);
  if (column) column.scrollTop = 0;
  updateCompareKeepButtons();
}

function renderCompareSteps(slotKey) {
  const holder = compareEl(slotKey, "steps");
  const slot = compareState.slots[slotKey];
  if (!holder) return;
  holder.innerHTML = "";
  const all = slot.pendingStep ? [...slot.steps, slot.pendingStep] : [...slot.steps];
  if (all.length === 0) {
    holder.classList.add("hidden");
    return;
  }
  holder.classList.remove("hidden");
  holder.appendChild(buildStepsDetails(all, { open: true }));
}

function flushCompareSlot(slotKey) {
  const slot = compareState.slots[slotKey];
  slot.renderPending = null;
  const contentEl = compareEl(slotKey, "content");
  const usageEl = compareEl(slotKey, "usage");
  const column = compareColumn(slotKey);
  if (!contentEl) return;
  const stick = column ? column.scrollHeight - column.scrollTop - column.clientHeight < 90 : false;
  contentEl.innerHTML = "";
  if (slot.error) {
    const err = document.createElement("p");
    err.className = "compare-error-text";
    err.textContent = `Erreur : ${slot.error}`;
    contentEl.appendChild(err);
  } else if (slot.content) {
    contentEl.innerHTML = renderMarkdown(slot.content);
    attachCodeCopyHandlers(contentEl);
  } else {
    const placeholder = document.createElement("p");
    placeholder.className = "compare-placeholder";
    placeholder.textContent = slot.done ? "(Réponse vide)" : "En attente de la réponse...";
    contentEl.appendChild(placeholder);
  }
  if (usageEl) {
    const usageText = buildUsageText(slot.usage);
    usageEl.textContent = usageText;
    usageEl.classList.toggle("hidden", !usageText);
  }
  if (stick && column) column.scrollTop = column.scrollHeight;
}

function handleCompareEvent(evt) {
  if (!evt || evt.type === "finished") return;
  if (evt.type === "init") {
    ["a", "b"].forEach((slotKey) => {
      const info = evt.models?.[slotKey];
      if (info) {
        const slot = compareState.slots[slotKey];
        slot.model_id = info.id || slot.model_id;
        slot.model_name = info.name || slot.model_name;
        const title = compareEl(slotKey, "title");
        if (title) title.textContent = slot.model_name;
      }
      setCompareStatus(slotKey, "Génération...", "running");
    });
    return;
  }
  const slotKey = evt.slot;
  const slot = compareState.slots[slotKey];
  if (!slot) return;
  if (evt.type === "token") {
    slot.content += evt.content || "";
    if (slot.renderPending === null) {
      slot.renderPending = requestAnimationFrame(() => flushCompareSlot(slotKey));
    }
  } else if (evt.type === "step_start") {
    slot.pendingStep = { tool: evt.tool, arguments: evt.arguments || {}, status: "running" };
    renderCompareSteps(slotKey);
  } else if (evt.type === "step") {
    slot.pendingStep = null;
    slot.steps.push(evt.step);
    renderCompareSteps(slotKey);
  } else if (evt.type === "confirm") {
    if (slot.pendingStep) {
      slot.pendingStep.status = "confirm";
      renderCompareSteps(slotKey);
    }
    const holder = compareEl(slotKey, "confirm");
    const column = compareColumn(slotKey);
    if (holder && column) {
      showConfirmCard(holder, evt, column, (approved) => {
        if (!slot.pendingStep) return;
        slot.pendingStep.status = approved ? "running" : "refused";
        renderCompareSteps(slotKey);
      });
    }
  } else if (evt.type === "done") {
    if (typeof evt.content === "string") slot.content = evt.content;
    if (Array.isArray(evt.steps) && evt.steps.length > 0) slot.steps = evt.steps;
    slot.pendingStep = null;
    renderCompareSteps(slotKey);
    slot.usage = evt.usage || null;
    slot.model_id = evt.model_id || slot.model_id;
    slot.model_name = evt.model_name || slot.model_name;
    const title = compareEl(slotKey, "title");
    if (title) title.textContent = slot.model_name;
    slot.done = true;
    setCompareStatus(slotKey, "Terminé", "done");
    if (slot.renderPending !== null) {
      cancelAnimationFrame(slot.renderPending);
      slot.renderPending = null;
    }
    flushCompareSlot(slotKey);
    updateCompareKeepButtons();
  } else if (evt.type === "error") {
    slot.error = evt.detail || "Erreur du fournisseur";
    setCompareStatus(slotKey, "Erreur", "error");
    if (slot.renderPending !== null) {
      cancelAnimationFrame(slot.renderPending);
      slot.renderPending = null;
    }
    flushCompareSlot(slotKey);
    updateCompareKeepButtons();
  } else if (evt.type === "slot_end") {
    if (slot.done) {
      setCompareStatus(slotKey, "Terminé", "done");
    } else if (slot.error) {
      setCompareStatus(slotKey, "Erreur", "error");
    } else {
      setCompareStatus(slotKey, "Arrêté", "stopped");
    }
    updateCompareKeepButtons();
  }
}

async function runCompare() {
  if (compareState.busy || compareState.keeping) return;
  const errorEl = document.getElementById("compare-error");
  const cmpInput = document.getElementById("compare-input");
  const message = (cmpInput?.value || "").trim();
  if (!message) {
    showStatus(errorEl, "Écrivez une question à comparer.", true);
    cmpInput?.focus();
    return;
  }
  if (state.models.length < 2) {
    showStatus(errorEl, "Ajoutez au moins deux modèles dans l'onglet Modèles pour lancer une comparaison.", true);
    return;
  }
  const modelA = document.getElementById("compare-model-a")?.value || "";
  const modelB = document.getElementById("compare-model-b")?.value || "";
  if (!modelA || !modelB) {
    showStatus(errorEl, "Choisissez deux modèles pour la comparaison.", true);
    return;
  }
  if (modelA === modelB) {
    showStatus(errorEl, "Choisissez deux modèles différents pour la comparaison.", true);
    return;
  }
  errorEl.classList.add("hidden");
  compareState.message = message;
  compareState.conversationId = getActiveConversation()?.id || null;
  resetCompareSlot("a", modelA);
  resetCompareSlot("b", modelB);
  setCompareStatus("a", "En attente", "running");
  setCompareStatus("b", "En attente", "running");
  compareState.busy = true;
  compareState.keeping = false;
  const controller = new AbortController();
  compareState.controller = controller;
  const runId = makeCompareRunId();
  compareState.runId = runId;
  updateCompareControls();
  updateCompareKeepButtons();
  const useAgent = Boolean(document.getElementById("compare-agent-toggle")?.checked);
  try {
    const res = await fetch("/api/compare/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        message,
        model_a_id: modelA,
        model_b_id: modelB,
        conversation_id: compareState.conversationId,
        use_agent: useAgent,
        run_id: runId,
      }),
    });
    if (!res.ok) {
      let detail = `Erreur serveur (${res.status})`;
      try {
        const errJson = await res.json();
        detail = errJson.detail || detail;
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        const line = part.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        let evt = null;
        try {
          evt = JSON.parse(line.slice(5).trim());
        } catch {
          continue;
        }
        handleCompareEvent(evt);
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      // Arrêt demandé par l'utilisateur : les partiels restent affichés.
    } else {
      showStatus(errorEl, err.message, true);
      ["a", "b"].forEach((slotKey) => {
        const slot = compareState.slots[slotKey];
        if (!slot.done && !slot.error) {
          slot.error = err.message;
          setCompareStatus(slotKey, "Erreur", "error");
          flushCompareSlot(slotKey);
        }
      });
    }
  } finally {
    ["a", "b"].forEach((slotKey) => {
      const slot = compareState.slots[slotKey];
      if (slot.renderPending !== null) {
        cancelAnimationFrame(slot.renderPending);
        slot.renderPending = null;
        flushCompareSlot(slotKey);
      }
      if (!slot.done && !slot.error) {
        setCompareStatus(slotKey, "Arrêté", "stopped");
      }
    });
    compareState.busy = false;
    compareState.controller = null;
    compareState.runId = null;
    updateCompareControls();
    updateCompareKeepButtons();
  }
}

async function stopCompare() {
  if (!compareState.busy) return;
  const runId = compareState.runId;
  if (runId) {
    try {
      await fetch("/api/chat/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId }),
        keepalive: true,
      });
    } catch {
      // L'arrêt côté client reste appliqué même si l'API n'est pas joignable.
    }
  }
  if (compareState.controller) compareState.controller.abort();
}

async function keepCompareAnswer(slotKey) {
  const slot = compareState.slots[slotKey];
  const errorEl = document.getElementById("compare-error");
  if (compareState.keeping || !slot.done || slot.error || !String(slot.content || "").trim()) return;
  if (compareState.busy) {
    await stopCompare();
  }
  compareState.keeping = true;
  updateCompareControls();
  updateCompareKeepButtons();
  const btn = compareEl(slotKey, "keep");
  const originalLabel = btn ? btn.textContent : "";
  if (btn) btn.textContent = "Conservation...";
  try {
    const data = await api("/api/compare/keep", {
      method: "POST",
      body: JSON.stringify({
        conversation_id: compareState.conversationId,
        message: compareState.message,
        model_id: slot.model_id,
        model_name: slot.model_name,
        reply: slot.content,
        steps: slot.steps,
        usage: slot.usage,
      }),
    });
    state.conversations = data.conversations;
    state.activeConvId = data.conversation.id;
    compareState.keeping = false;
    closeCompareModal();
    switchView("chat");
    renderConversations();
    renderMessages();
    showToast(`Réponse de ${slot.model_name} conservée dans la discussion.`);
  } catch (err) {
    showStatus(errorEl, err.message, true);
    compareState.keeping = false;
  } finally {
    if (btn) btn.textContent = originalLabel;
    updateCompareControls();
    updateCompareKeepButtons();
  }
}

function openCompareModal() {
  closeTopbarMenu();
  const modal = document.getElementById("compare-modal");
  if (!modal || modal.classList.contains("hidden") === false) {
    if (modal) modal.classList.remove("hidden");
    return;
  }
  populateCompareModels();
  const modelA = document.getElementById("compare-model-a")?.value || "";
  const modelB = document.getElementById("compare-model-b")?.value || "";
  resetCompareSlot("a", modelA);
  resetCompareSlot("b", modelB);
  const errorEl = document.getElementById("compare-error");
  errorEl.classList.add("hidden");
  const chatInput = document.getElementById("chat-input");
  const cmpInput = document.getElementById("compare-input");
  if (cmpInput && !cmpInput.value.trim() && chatInput?.value.trim()) cmpInput.value = chatInput.value;
  modal.classList.remove("hidden");
  document.body.classList.add("modal-open");
  updateCompareControls();
  updateCompareKeepButtons();
  if (state.models.length < 2) {
    showStatus(errorEl, "Ajoutez au moins deux modèles dans l'onglet Modèles pour comparer.", true);
  }
  setTimeout(() => cmpInput?.focus(), 30);
}

function closeCompareModal() {
  if (compareState.busy) stopCompare();
  const modal = document.getElementById("compare-modal");
  if (modal) modal.classList.add("hidden");
  document.body.classList.remove("modal-open");
}

document.getElementById("compare-open-btn")?.addEventListener("click", openCompareModal);
document.getElementById("compare-menu-btn")?.addEventListener("click", openCompareModal);
document.getElementById("compare-close-btn")?.addEventListener("click", closeCompareModal);
document.getElementById("compare-modal")?.addEventListener("click", (e) => {
  if (e.target === e.currentTarget) closeCompareModal();
});
document.getElementById("compare-run-btn")?.addEventListener("click", runCompare);
document.getElementById("compare-stop-btn")?.addEventListener("click", stopCompare);
document.getElementById("compare-keep-a")?.addEventListener("click", () => keepCompareAnswer("a"));
document.getElementById("compare-keep-b")?.addEventListener("click", () => keepCompareAnswer("b"));
document.getElementById("compare-input")?.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    runCompare();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  const modal = document.getElementById("compare-modal");
  if (modal && !modal.classList.contains("hidden")) closeCompareModal();
});

/* --- Init --- */
async function init() {
  initSidebarState();
  try {
    const data = await api("/api/state");
    state.config = data.config;
    state.models = data.models;
    state.localFiles = data.local_files || [];
    state.downloads = data.downloads || [];
    state.incompleteDownloads = data.incomplete_downloads || [];
    state.plugins = data.plugins;
    state.tasks = data.tasks;
    state.profiles = data.profiles || [];
    state.conversations = data.conversations;
    state.activeConvId = data.conversations[0]?.id || null;
    renderAll();
    scheduleDownloadPolling();
    if (state.config.check_updates !== false) checkForUpdates();
  } catch (err) {
    showToast(`Impossible de charger l'application : ${err.message}`, true);
  }
}

updateModelDetectAssist();
init();
