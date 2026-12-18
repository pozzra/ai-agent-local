'use strict';

/* Rxaa LLM — local Ollama chat and Tiny-SD image generation. Created by Rxaa. */

function ollamaApiUrl(localPath, proxyPath, hostname) {
  const clientHostname = hostname === undefined ? location.hostname : hostname;
  return isLoopbackHost(clientHostname)
    ? proxyPath
    : 'http://127.0.0.1:11434' + localPath;
}

const OLLAMA_LOCAL_PROXY = isLoopbackHost(location.hostname);
const OLLAMA_TAGS_URL = ollamaApiUrl('/api/tags', '/api/ollama/tags');
const OLLAMA_CHAT_URL = ollamaApiUrl('/v1/chat/completions', '/api/ollama/chat');
const GROQ_CHAT_URL = '/api/groq/chat';
const GROQ_MODELS_URL = '/api/groq/models';
const OLLAMA_PULL_URL = ollamaApiUrl('/api/pull', '/api/ollama/pull');
const OLLAMA_DELETE_URL = ollamaApiUrl('/api/delete', '/api/ollama/delete');
const OLLAMA_RECOMMENDED_MODEL = 'qwen2.5-coder:3b';
const IMAGE_MODEL_ID = 'segmind/tiny-sd';
const MAX_AUTO_TRIES = 4;
const MAX_ATTACHMENTS = 6;
const MAX_IMAGE_BYTES = 12 * 1024 * 1024;
const MAX_TEXT_BYTES = 256 * 1024;
const IMAGE_MAX_SIDE = 1400;
const SYSTEM_PROMPT =
  'You are Rxaa LLM, a helpful, accurate assistant. You can analyze images and attached text files. Answer clearly and use Markdown when it improves readability. If you are unsure, say so.';

const LS = {
  provider: 'fmai.provider.v2',
  model: 'fmai.model',
  temp: 'fmai.temp',
  theme: 'fmai.theme',
  chats: 'fmai.chats',
  activeChat: 'fmai.activeChat',
  legacyMessages: 'fmai.messages',
};

const RETRYABLE_STATUS = new Set([402, 404, 408, 429, 500, 502, 503, 504]);
const THEME_CHOICES = new Set(['light', 'dark', 'system']);
const TEXT_FILE = /\.(txt|md|markdown|csv|json|js|ts|tsx|jsx|py|html|css|scss|xml|yml|yaml|log|sh|ps1|java|c|cpp|h|hpp|rs|go|rb|php|sql|env|ini|toml)$/i;

const state = {
  models: [],
  modelsAt: 0,
  discoveryId: 0,
  ollamaReachable: null,
  downloadingModel: false,
  deletingModel: '',
  modelManagementStatus: '',
  downloadStatus: '',
  imageModelLoading: false,
  imageModelDownloading: false,
  imageModelReady: false,
  imageRuntimeAvailable: false,
  imageGenerating: false,
  ollamaCatalog: {
    items: [],
    page: 1,
    hasMore: false,
    loading: false,
    query: '',
    sort: 'popular',
  },
  chats: [],
  activeChatId: null,
  messages: [],
  draftAttachments: [],
  attachmentReading: false,
  editingId: null,
  editBackup: null,
  streaming: false,
  abort: null,
  cooldown: new Map(),
  provider: 'ollama',
  selected: 'auto',
  theme: 'system',
};

let imageViewerTrigger = null;

const els = {
  netStatus: document.getElementById('netStatus'),
  statusText: document.getElementById('statusText'),
  themeBtn: document.getElementById('themeBtn'),
  themeOptions: document.getElementById('themeOptions'),
  themeBadge: document.getElementById('themeBadge'),
  sidebar: document.getElementById('sidebar'),
  sidebarClose: document.getElementById('sidebarClose'),
  menuBtn: document.getElementById('menuBtn'),
  scrim: document.getElementById('scrim'),
  chatList: document.getElementById('chatList'),
  sidebarModelCount: document.getElementById('sidebarModelCount'),
  sidebarUpdated: document.getElementById('sidebarUpdated'),
  openSettingsBtn: document.getElementById('openSettings'),
  settingsScrim: document.getElementById('settingsScrim'),
  closeSettingsBtn: document.getElementById('closeSettings'),
  refreshModal: document.getElementById('refreshModal'),
  modelSelect: document.getElementById('modelSelect'),
  providerOptions: document.getElementById('providerOptions'),
  providerBadge: document.getElementById('providerBadge'),
  providerNote: document.getElementById('providerNote'),
  modelDescription: document.getElementById('modelDescription'),
  ollamaSetup: document.getElementById('ollamaSetup'),
  ollamaSetupNote: document.getElementById('ollamaSetupNote'),
  ollamaInstallHelp: document.getElementById('ollamaInstallHelp'),
  ollamaWindowsSetup: document.getElementById('ollamaWindowsSetup'),
  ollamaOriginCommand: document.getElementById('ollamaOriginCommand'),
  copyOllamaOriginCommand: document.getElementById('copyOllamaOriginCommand'),
  retryOllamaBtn: document.getElementById('retryOllamaBtn'),
  ollamaModelList: document.getElementById('ollamaModelList'),
  ollamaBrowseBtn: document.getElementById('ollamaBrowseBtn'),
  ollamaCatalogScrim: document.getElementById('ollamaCatalogScrim'),
  closeOllamaCatalogBtn: document.getElementById('closeOllamaCatalog'),
  ollamaCatalogForm: document.getElementById('ollamaCatalogForm'),
  ollamaCatalogQuery: document.getElementById('ollamaCatalogQuery'),
  ollamaCatalogSort: document.getElementById('ollamaCatalogSort'),
  ollamaCatalogStatus: document.getElementById('ollamaCatalogStatus'),
  ollamaCatalogResults: document.getElementById('ollamaCatalogResults'),
  ollamaCatalogMoreBtn: document.getElementById('ollamaCatalogMore'),
  downloadModelBtn: document.getElementById('downloadModelBtn'),
  downloadModelStatus: document.getElementById('downloadModelStatus'),
  autoBadge: document.getElementById('autoBadge'),
  autoBtn: document.getElementById('autoBtn'),
  refreshBtn: document.getElementById('refreshBtn'),
  imageGenBtn: document.getElementById('imageGenBtn'),
  imageGenScrim: document.getElementById('imageGenScrim'),
  closeImageGenBtn: document.getElementById('closeImageGen'),
  cancelImageGenBtn: document.getElementById('cancelImageGen'),
  imageGenForm: document.getElementById('imageGenForm'),
  refreshImageModelBtn: document.getElementById('refreshImageModel'),
  downloadImageModelBtn: document.getElementById('downloadImageModel'),
  imageGenPrompt: document.getElementById('imageGenPrompt'),
  imageGenNegative: document.getElementById('imageGenNegative'),
  imageGenStatus: document.getElementById('imageGenStatus'),
  generateImageBtn: document.getElementById('generateImageBtn'),
  imageViewerScrim: document.getElementById('imageViewerScrim'),
  closeImageViewerBtn: document.getElementById('closeImageViewer'),
  imageViewerImage: document.getElementById('imageViewerImage'),
  imageViewerDownload: document.getElementById('imageViewerDownload'),
  temp: document.getElementById('temp'),
  tempValue: document.getElementById('tempValue'),
  updatedAt: document.getElementById('updatedAt'),
  newChatBtn: document.getElementById('newChatBtn'),
  brandHome: document.getElementById('brandHome'),
  emptyState: document.getElementById('emptyState'),
  messageList: document.getElementById('messageList'),
  suggestions: document.getElementById('suggestions'),
  messages: document.getElementById('messages'),
  composer: document.getElementById('composer'),
  input: document.getElementById('input'),
  sendBtn: document.getElementById('sendBtn'),
  attachBtn: document.getElementById('attachBtn'),
  fileInput: document.getElementById('fileInput'),
  attachmentTray: document.getElementById('attachmentTray'),
  editNote: document.getElementById('editNote'),
  cancelEdit: document.getElementById('cancelEdit'),
  clearHistoryBtn: document.getElementById('clearHistoryBtn'),
  streamHint: document.getElementById('streamHint'),
  toast: document.getElementById('toast'),
  greeting: document.getElementById('greeting'),
};

const rafMap = new WeakMap();
let toastTimer = 0;

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

function uid() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) return crypto.randomUUID();
  return 'm' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

function esc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => {
    switch (ch) {
      case '&': return '&amp;';
      case '<': return '&lt;';
      case '>': return '&gt;';
      case '"': return '&quot;';
      default: return '&#39;';
    }
  });
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function loadJSON(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function store(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* storage can be unavailable or full */
  }
}

function removeStore(key) {
  try {
    localStorage.removeItem(key);
  } catch {
    /* ignore */
  }
}

function formatCtx(n) {
  if (!n) return '—';
  if (n >= 1000000) {
    const value = n / 1000000;
    return (Number.isInteger(value) ? value : value.toFixed(1)) + 'M';
  }
  if (n >= 1000) return Math.round(n / 1000) + 'K';
  return String(n);
}

function timeAgo(ts) {
  const secs = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (secs < 45) return 'just now';
  if (secs < 90) return '1 min ago';
  if (secs < 3600) return Math.round(secs / 60) + ' min ago';
  const hours = Math.round(secs / 3600);
  return hours + (hours === 1 ? ' hour ago' : ' hours ago');
}

function modelCountLabel(count, local = state.provider === 'ollama') {
  const noun = local ? 'local model' : state.provider === 'groq' ? 'Groq model' : 'free model';
  return count + ' ' + noun + (count === 1 ? '' : 's');
}

function displayModelName(id) {
  if (!id || id === 'auto') return 'Auto';
  const known = state.models.find((m) => m.id === id);
  if (known) return known.name;
  const tail = String(id).split('/').pop() || id;
  return tail.replace(/:free$/, '');
}

/* ------------------------------------------------------------------ */
/* theme                                                               */
/* ------------------------------------------------------------------ */

function systemPrefersDark() {
  return Boolean(
    window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
  );
}

function resolveTheme(choice) {
  return choice === 'system'
    ? systemPrefersDark() ? 'dark' : 'light'
    : choice === 'dark' ? 'dark' : 'light';
}

function updateThemeUI(resolved) {
  const choice = state.theme;
  const isDark = resolved === 'dark';

  if (els.themeBtn) {
    const label = isDark ? 'Switch to light mode' : 'Switch to dark mode';
    els.themeBtn.title = label;
    els.themeBtn.setAttribute('aria-label', label);
  }

  if (els.themeBadge) {
    els.themeBadge.textContent =
      choice === 'system' ? 'System' : choice === 'dark' ? 'Dark' : 'Light';
  }

  if (els.themeOptions) {
    els.themeOptions.querySelectorAll('[data-theme-choice]').forEach((button) => {
      const active = button.dataset.themeChoice === choice;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
  }
}

function applyTheme(choice, persist) {
  const next = THEME_CHOICES.has(choice) ? choice : 'system';
  state.theme = next;
  const resolved = resolveTheme(next);

  document.documentElement.dataset.theme = resolved;
  document.documentElement.style.colorScheme = resolved;

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', resolved === 'dark' ? '#262624' : '#faf9f5');

  if (persist) store(LS.theme, next);
  updateThemeUI(resolved);
}

function initTheme() {
  let saved = 'system';
  try {
    saved = localStorage.getItem(LS.theme) || 'system';
  } catch {
    /* use system */
  }

  applyTheme(saved, true);

  if (window.matchMedia) {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => {
      if (state.theme === 'system') applyTheme('system', false);
    };
    if (media.addEventListener) media.addEventListener('change', onChange);
    else if (media.addListener) media.addListener(onChange);
  }
}

function initAutoJoin() {
  /* Show auto-badge and ensure model select defaults to 'auto' */
  if (els.autoBadge) {
    els.autoBadge.hidden = false;
  }
  if (els.autoBtn) {
    els.autoBtn.addEventListener('click', () => {
      /* Switch model select to 'auto' and trigger discovery */
      state.selected = 'auto';
      if (els.modelSelect) {
        els.modelSelect.value = 'auto';
        store(LS.model, 'auto');
      }
      /* Hide badge, start model discovery */
      if (els.autoBadge) els.autoBadge.hidden = true;
      discoverModels({ force: true });
    });
  }
}

function initVoiceInput() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) return;
  const recognition = new SpeechRecognition();

  recognition.continuous = false;
  recognition.interimResults = false;
  recognition.lang = 'en-US';

  let isListening = false;

  const voiceBtn = document.getElementById('voiceBtn');
  if (!voiceBtn) return;

  // Swap the SVG icons inside the button
  const voiceIcon = voiceBtn.querySelector('svg:first-child');
  const stopIcon = voiceBtn.querySelector('.icon-stop');

  function startListening() {
    if (isListening) return;
    try {
      recognition.start();
      isListening = true;
      // Show stop icon, hide voice icon
      if (voiceIcon) voiceIcon.hidden = true;
      if (stopIcon) stopIcon.hidden = false;
      voiceBtn.setAttribute('aria-label', 'Listening... Speak now');
      toast('Listening... Speak now', 'ok');
    } catch (error) {
      toast('Could not start voice input: ' + error.message, 'error');
    }
  }

  function stopListening() {
    if (!isListening) return;
    recognition.stop();
    isListening = false;
    // Show voice icon, hide stop icon
    if (voiceIcon) voiceIcon.hidden = false;
    if (stopIcon) stopIcon.hidden = true;
    voiceBtn.setAttribute('aria-label', 'Send voice message');
    toast('Voice input stopped', 'ok');
  }

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    document.getElementById('input').focus();
    document.getElementById('input').value = transcript;
    document.getElementById('input').dispatchEvent(new Event('input', { bubbles: true }));
    stopListening();
  };

  recognition.onerror = (event) => {
    stopListening();
    toast('Voice recognition error: ' + event.error, 'error');
  };

  recognition.onend = () => {
    if (isListening) {
      // Auto-restart if still speaking
      startListening();
    }
  };

  voiceBtn.addEventListener('click', () => {
    if (isListening) {
      stopListening();
    } else {
      startListening();
    }
  });

  // Also allow Esc to stop listening
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isListening) {
      e.preventDefault();
      stopListening();
    }
  });
}

/* ------------------------------------------------------------------ */
/* markdown (small, safe renderer)                                     */
/* ------------------------------------------------------------------ */

function inlineFormat(text) {
  let out = esc(text);
  const codes = [];

  out = out.replace(/`([^`]+)`/g, (_, code) => {
    codes.push(code);
    return '\u0000C' + (codes.length - 1) + '\u0000';
  });

  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
  out = out.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );

  out = out.replace(/\u0000C(\d+)\u0000/g, (_, index) => '<code>' + codes[Number(index)] + '</code>');
  return out;
}

function renderProse(text) {
  if (!text) return '';

  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const inline = inlineFormat;

  let html = '';
  let list = null;
  let paragraph = [];

  const closeList = () => {
    if (list) {
      html += '</' + list + '>';
      list = null;
    }
  };

  const flushParagraph = () => {
    if (paragraph.length) {
      html += '<p>' + paragraph.map(inline).join('<br>') + '</p>';
      paragraph = [];
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();

    if (!line.trim()) {
      flushParagraph();
      closeList();
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      closeList();
      const level = Math.min(4, heading[1].length);
      html += '<h' + level + '>' + inline(heading[2]) + '</h' + level + '>';
      continue;
    }

    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      flushParagraph();
      closeList();
      html += '<hr>';
      continue;
    }

    if (/^>\s?/.test(line)) {
      flushParagraph();
      closeList();
      html += '<blockquote>' + inline(line.replace(/^>\s?/, '')) + '</blockquote>';
      continue;
    }

    const bullet = line.match(/^\s*[-*+]\s+(.+)$/);
    if (bullet) {
      flushParagraph();
      if (list !== 'ul') {
        closeList();
        html += '<ul>';
        list = 'ul';
      }
      html += '<li>' + inline(bullet[1]) + '</li>';
      continue;
    }

    const numbered = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (numbered) {
      flushParagraph();
      if (list !== 'ol') {
        closeList();
        html += '<ol>';
        list = 'ol';
      }
      html += '<li>' + inline(numbered[1]) + '</li>';
      continue;
    }

    closeList();
    paragraph.push(line);
  }

  flushParagraph();
  closeList();
  return html;
}

function renderMarkdown(source) {
  const parts = String(source == null ? '' : source).split('```');
  let html = '';

  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 1) {
      let body = parts[i];
      let lang = '';

      const newline = body.indexOf('\n');
      if (newline !== -1) {
        const first = body.slice(0, newline).trim();
        if (first && /^[\w+#.-]+$/.test(first)) {
          lang = first;
          body = body.slice(newline + 1);
        }
      }

      const code = body.replace(/\n$/, '');
      const label = lang || 'code';
      html +=
        '<div class="code-block">' +
        '<div class="code-head">' +
        '<span class="code-lang">' +
        esc(label) +
        '</span>' +
        '<button type="button" class="code-copy" aria-label="Copy code">' +
        '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
        '<rect x="9" y="9" width="11" height="11" rx="2"></rect>' +
        '<path d="M5 15V5a2 2 0 0 1 2-2h10"></path></svg>' +
        '<span class="code-copy-label">Copy</span>' +
        '</button>' +
        '</div>' +
        '<pre><code' +
        (lang ? ' class="lang-' + esc(lang) + '"' : '') +
        '>' +
        esc(code) +
        '</code></pre>' +
        '</div>';
    } else {
      html += renderProse(parts[i]);
    }
  }

  return html;
}

/* ------------------------------------------------------------------ */
/* model discovery                                                     */
/* ------------------------------------------------------------------ */

function setStatus(kind, text) {
  els.netStatus.dataset.state = kind;
  els.statusText.textContent = text;
  els.netStatus.title = text;
}

function updateUpdatedAt() {
  if (!state.modelsAt) return;
  const when = timeAgo(state.modelsAt);
  els.updatedAt.textContent = state.provider === 'ollama'
    ? 'Local model list checked ' + when + '.'
    : 'List updated ' + when + ' · auto-refresh every 30 minutes.';
  if (els.sidebarUpdated) {
    els.sidebarUpdated.textContent = state.provider === 'ollama'
      ? 'Ollama · checked ' + when
      : 'Updated ' + when + ' · auto-refresh';
  }
}

function updateModelCounts() {
  const noun = state.provider === 'ollama'
    ? 'local models'
    : state.provider === 'groq' ? 'Groq models' : 'free models';
  const text = state.models.length
    ? modelCountLabel(state.models.length)
    : 'No ' + noun;
  if (els.sidebarModelCount) els.sidebarModelCount.textContent = text;
  if (els.sidebarUpdated && !state.modelsAt) {
    els.sidebarUpdated.textContent = 'Discovery in progress';
  }
}

function renderModels() {
  const selectedModel = state.models.find((model) => model.id === state.selected);
  const forceAuto = Boolean(
    selectedModel && state.provider === 'ollama' && !isOllamaChatModel(selectedModel)
  );
  const previous = forceAuto ? 'auto' : state.selected;
  const autoLabel = state.provider === 'ollama'
    ? 'Auto — best local model'
    : 'Auto — best Groq model';
  const options = ['<option value="auto">' + autoLabel + '</option>'];

  for (const model of state.models) {
    const chatCapable = state.provider !== 'ollama' || isOllamaChatModel(model);
    const capabilityNote = chatCapable
      ? ''
      : model.capabilities && model.capabilities.includes('decision')
        ? ' · Decision only (not chat)'
        : ' · Not chat-capable';
    const context = model.ctx ? ' · ' + formatCtx(model.ctx) : '';
    options.push(
      '<option' +
        (chatCapable ? '' : ' disabled') +
        ' value="' +
        esc(model.id) +
        '">' +
        esc(model.name) +
        context +
        (model.vision ? ' · Vision' : '') +
        capabilityNote +
        '</option>'
    );
  }

  els.modelSelect.innerHTML = options.join('');

  const stillExists =
    previous === 'auto' ||
    state.models.some(
      (model) =>
        model.id === previous &&
        (state.provider !== 'ollama' || isOllamaChatModel(model))
    );
  state.selected = stillExists ? previous : 'auto';
  if (forceAuto || !stillExists) store(LS.model, 'auto');
  els.modelSelect.value = state.selected;

  updateModelCounts();
  refreshModelPills();
  updateOllamaSetup();
  if (!els.ollamaCatalogScrim.hidden) renderOllamaCatalog();
}

async function fallBackToGroq() {
  if (state.provider !== 'ollama') return false;

  state.provider = 'groq';
  state.selected = 'auto';
  store(LS.model, 'auto');
  state.cooldown.clear();
  state.models = [];
  state.modelsAt = 0;

  updateProviderUI();
  renderModels();
  updateModelCounts();
  await discoverModels();

  if (state.provider === 'groq' && state.models.length) {
    toast('Ollama is unavailable. Using Groq Cloud; chat is sent to Groq.', 'ok');
  }
  return true;
}

function refreshModelPills() {
  els.messageList.querySelectorAll('.msg-assistant').forEach((article) => {
    const message = state.messages.find((item) => item.id === article.dataset.id);
    const pill = article.querySelector('.model-pill');
    if (message && message.model && pill) {
      pill.textContent = displayModelName(message.model);
      pill.title = message.model;
    }
  });
}

async function discoverModels() {
  const local = state.provider === 'ollama';
  if (state.provider === 'groq') {
    const discoveryId = ++state.discoveryId;
    els.updatedAt.textContent = 'Checking Groq models…';
    if (els.sidebarUpdated) els.sidebarUpdated.textContent = 'Discovery in progress';
    els.refreshBtn.classList.add('spinning');
    setStatus('loading', 'Checking Groq chat access…');
    try {
      const response = await fetch(GROQ_MODELS_URL, { headers: { Accept: 'application/json' } });
      const body = await response.text();
      let payload;
      try {
        payload = body ? JSON.parse(body) : {};
      } catch {
        if (response.status === 404) {
          throw new Error(
            'Groq model API route not found. Restart the local server or ensure the deployment includes /api/groq/models.'
          );
        }
        throw new Error('Groq model API returned a non-JSON response (HTTP ' + response.status + ').');
      }
      if (!response.ok) throw new Error(payload.error || 'Groq returned HTTP ' + response.status + '.');
      if (discoveryId !== state.discoveryId) return;
      state.models = Array.isArray(payload.models) ? payload.models : [];
      if (!state.models.length) throw new Error('No chat models are available for this Groq API key.');
      state.modelsAt = Date.now();
      renderModels();
      setStatus('ok', 'Groq ready');
      updateUpdatedAt();
    } catch (error) {
      if (discoveryId !== state.discoveryId) return;
      state.models = [];
      state.modelsAt = 0;
      renderModels();
      setStatus('error', 'Groq unavailable');
      const message = error.message || 'Could not reach the Groq chat service.';
      els.updatedAt.textContent = message;
      if (els.sidebarUpdated) els.sidebarUpdated.textContent = 'Check Groq setup';
      toast('Could not load Groq models: ' + message, 'error');
    } finally {
      if (discoveryId === state.discoveryId) els.refreshBtn.classList.remove('spinning');
    }
    return;
  }
  if (!local) throw new Error('Unsupported chat provider.');

  const discoveryId = ++state.discoveryId;
  els.updatedAt.textContent = 'Checking the local Ollama model list…';
  if (els.sidebarUpdated) els.sidebarUpdated.textContent = 'Discovery in progress';
  els.refreshBtn.classList.add('spinning');
  setStatus('loading', 'Finding local Ollama models…');

  try {
    const response = await fetch(OLLAMA_TAGS_URL, { headers: { Accept: 'application/json' } });
    state.ollamaReachable = true;
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(
        'Ollama returned HTTP ' + response.status + (detail ? ': ' + detail : '')
      );
    }
    const payload = await response.json();
    const installed = Array.isArray(payload && payload.models) ? payload.models : [];
    const available = installed
      .filter((model) => model && typeof (model.name || model.model) === 'string')
      .map((model) => {
        const id = model.name || model.model;
        return {
          id,
          name: id,
          ctx: 0,
          created: 0,
          vision: false,
          score: 0,
          capabilities: Array.isArray(model.capabilities) ? model.capabilities : null,
        };
      });
    if (!available.length) {
      throw new Error(
        'No local models are installed. Run `ollama pull qwen2.5-coder:3b` or pull another model first.'
      );
    }
    if (!available.some(isOllamaChatModel)) {
      throw new Error('No chat-capable Ollama models are installed.');
    }

    if (discoveryId !== state.discoveryId) return;
    state.models = available;
    state.modelsAt = Date.now();

    renderModels();
    updateOllamaSetup();
    setStatus('ok', modelCountLabel(available.length, true) + ' ready');
    updateUpdatedAt();
  } catch (error) {
    if (discoveryId !== state.discoveryId) return;
    const message = local && error.name === 'TypeError'
      ? ollamaConnectionErrorMessage()
      : error.message;
    if (error.name === 'TypeError') state.ollamaReachable = false;
    if (await fallBackToGroq()) return;
    state.models = [];
    state.modelsAt = 0;
    renderModels();
    updateModelCounts();
    updateOllamaSetup();
    setStatus(
      'error',
      message.startsWith('No local models are installed') ? 'No local models installed' : 'Ollama unavailable'
    );
    els.updatedAt.textContent = message;
    if (els.sidebarModelCount) els.sidebarModelCount.textContent = 'No local models';
    if (els.sidebarUpdated) els.sidebarUpdated.textContent = 'Check Ollama setup';
    toast('Could not load local Ollama models: ' + message, 'error');
    if (!OLLAMA_LOCAL_PROXY && state.ollamaReachable === false) openSettings();
  } finally {
    if (discoveryId === state.discoveryId) {
      els.refreshBtn.classList.remove('spinning');
    }
  }
}

function updateOllamaSetup() {
  if (!els.ollamaSetup) return;
  const local = state.provider === 'ollama';
  const hasModels = state.models.length > 0;
  const managingModels = state.downloadingModel || Boolean(state.deletingModel);
  els.ollamaSetup.hidden = !local;
  els.ollamaSetupNote.textContent = hasModels
    ? state.models.length + ' local model' + (state.models.length === 1 ? '' : 's') +
      ' installed and ready. Use the catalog below to find more.'
    : !OLLAMA_LOCAL_PROXY && state.ollamaReachable === false
      ? 'Ollama is not reachable from this browser. Install Ollama if needed, then allow this website in Ollama and restart it.'
      : 'No local model yet? Download Qwen 2.5 Coder or browse Ollama’s catalog. Ollama must be running.';
  if (els.ollamaInstallHelp) {
    els.ollamaInstallHelp.hidden = OLLAMA_LOCAL_PROXY || state.ollamaReachable !== false;
    if (els.ollamaWindowsSetup) {
      els.ollamaWindowsSetup.hidden = !/Win/i.test(navigator.userAgent);
    }
    if (els.ollamaOriginCommand) {
      const origin = location.origin.replace(/'/g, "''");
      els.ollamaOriginCommand.textContent =
        "$origin = '" + origin + "'\n" +
        "$current = [Environment]::GetEnvironmentVariable('OLLAMA_ORIGINS', 'User')\n" +
        "$origins = @($current -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })\n" +
        "if ($origins -notcontains $origin) { $origins += $origin }\n" +
        "[Environment]::SetEnvironmentVariable('OLLAMA_ORIGINS', ($origins -join ','), 'User')";
    }
  }
  els.ollamaModelList.replaceChildren();
  for (const model of state.models) {
    const item = document.createElement('li');
    const name = model.name || model.id;
    const label = document.createElement('span');
    label.className = 'ollama-model-name';
    label.textContent = name;
    item.appendChild(label);

    const deleteButton = document.createElement('button');
    deleteButton.type = 'button';
    deleteButton.className = 'btn btn-ghost btn-sm btn-danger ollama-model-delete';
    deleteButton.textContent = state.deletingModel === model.id ? 'Deleting…' : 'Delete';
    deleteButton.setAttribute('aria-label', 'Delete local model ' + name);
    deleteButton.disabled = managingModels;
    deleteButton.addEventListener('click', () => deleteOllamaModel(model.id));
    item.appendChild(deleteButton);
    els.ollamaModelList.appendChild(item);
  }
  els.ollamaModelList.hidden = !local || !hasModels;
  els.ollamaBrowseBtn.disabled = managingModels;
  els.downloadModelBtn.hidden = hasModels;
  els.downloadModelBtn.disabled = managingModels || state.ollamaReachable === false;
  els.downloadModelBtn.textContent = managingModels
    ? state.deletingModel ? 'Deleting…' : 'Downloading…'
    : 'Download recommended model';
  if (state.downloadingModel) {
    els.downloadModelStatus.textContent = state.downloadStatus;
  } else if (state.deletingModel) {
    els.downloadModelStatus.textContent = 'Deleting ' + state.deletingModel + '…';
  } else if (state.modelManagementStatus) {
    els.downloadModelStatus.textContent = state.modelManagementStatus;
  } else if (hasModels) {
    els.downloadModelStatus.textContent =
      state.downloadStatus === 'Model installed and ready.'
        ? state.downloadStatus
        : 'A local model is ready to use.';
  } else {
    els.downloadModelStatus.textContent =
      state.downloadStatus || 'Ollama is ready. Download a model to start chatting.';
  }
}

function openOllamaCatalog() {
  if (state.provider !== 'ollama' || !els.ollamaCatalogScrim.hidden) return;
  els.ollamaCatalogScrim.hidden = false;
  if (!state.ollamaCatalog.items.length) loadOllamaCatalog(true);
  requestAnimationFrame(() => els.ollamaCatalogQuery.focus({ preventScroll: true }));
}

function closeOllamaCatalog() {
  if (els.ollamaCatalogScrim.hidden) return;
  els.ollamaCatalogScrim.hidden = true;
  els.ollamaBrowseBtn.focus({ preventScroll: true });
}

function isLoopbackHost(hostname) {
  return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]';
}

function ollamaConnectionErrorMessage() {
  if (!OLLAMA_LOCAL_PROXY) {
    return (
      'Could not reach Ollama on this device at 127.0.0.1:11434. Make sure Ollama is running, ' +
      'allow the website origin ' + location.origin +
      ' in OLLAMA_ORIGINS, restart Ollama, and allow local-network access if your browser asks. ' +
      'Remote website chat connects to your Ollama, not the website host.'
    );
  }
  return 'Could not reach local Ollama. Make sure Ollama and the RXAA LLM app server are running.';
}

function setImageGenStatus(message, kind) {
  els.imageGenStatus.textContent = message;
  els.imageGenStatus.classList.toggle('is-error', kind === 'error');
  els.imageGenStatus.classList.toggle('is-ok', kind === 'ok');
}

async function imageApi(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === 'TypeError') {
      throw new Error('Could not reach the local RXAA LLM server.');
    }
    throw error;
  }

  const raw = await response.text();
  let payload = null;
  try {
    payload = raw ? JSON.parse(raw) : null;
  } catch {
    if (response.ok) throw new Error('The local image service returned invalid JSON.');
  }
  if (!response.ok || !payload || payload.ok !== true) {
    const detail = payload && payload.error ? String(payload.error) : raw.slice(0, 500);
    const error = new Error(
      detail || 'The local image service returned HTTP ' + response.status + '.'
    );
    error.status = response.status;
    throw error;
  }
  return payload;
}

async function runImageJob(path, options, onProgress) {
  const deadline = Date.now() + 30 * 60 * 1000;
  let accepted;
  while (!accepted) {
    try {
      accepted = await imageApi(path, options);
    } catch (error) {
      if (error.status !== 409) throw error;
      if (Date.now() >= deadline) {
        throw new Error('Local image task timed out after 30 minutes.');
      }
      if (onProgress) onProgress('busy');
      await sleep(2500);
    }
  }
  const jobId = accepted.job_id;
  if (typeof jobId !== 'string' || !/^[a-f0-9]{32}$/i.test(jobId)) {
    throw new Error('The local image service returned an invalid task ID.');
  }

  while (Date.now() < deadline) {
    await sleep(1200);
    const job = await imageApi('/api/image/jobs/' + encodeURIComponent(jobId), {
      headers: { Accept: 'application/json' },
    });
    if (job.done === true) {
      if (!job.result || typeof job.result !== 'object') {
        throw new Error('The local image task finished without returning a result.');
      }
      return job.result;
    }
    if (onProgress) onProgress(job.action);
  }
  throw new Error('Local image task timed out after 30 minutes.');
}

function updateImageModelControls() {
  const busy = state.imageModelLoading || state.imageModelDownloading || state.imageGenerating;
  els.refreshImageModelBtn.disabled = busy;
  els.downloadImageModelBtn.disabled =
    busy || !state.imageRuntimeAvailable || state.imageModelReady;
  els.generateImageBtn.disabled = busy || !state.imageRuntimeAvailable;
  els.imageGenPrompt.disabled = state.imageGenerating;
  els.imageGenNegative.disabled = state.imageGenerating;
}

function openImageGenerator() {
  els.imageGenScrim.hidden = false;
  requestAnimationFrame(() => els.imageGenPrompt.focus({ preventScroll: true }));
  if (!state.imageModelLoading) refreshImageModelStatus();
}

function closeImageGenerator() {
  if (state.imageGenerating || state.imageModelDownloading) {
    toast('The local image task will continue after you close this dialog.', 'ok');
  }
  els.imageGenScrim.hidden = true;
  els.imageGenBtn.focus({ preventScroll: true });
}

async function refreshImageModelStatus() {
  if (state.imageModelLoading || state.imageModelDownloading) return;
  state.imageModelLoading = true;
  updateImageModelControls();
  setImageGenStatus('Checking the local image runtime…');
  try {
    const status = await imageApi('/api/image/status', {
      headers: { Accept: 'application/json' },
    });
    state.imageRuntimeAvailable = status.runtime_available === true;
    state.imageModelReady = status.model_downloaded === true;
    if (!state.imageRuntimeAvailable) {
      setImageGenStatus(
        status.error || 'Install the optional local image runtime to continue.',
        'error'
      );
    } else if (state.imageModelReady) {
      setImageGenStatus(IMAGE_MODEL_ID + ' is downloaded and ready. Images are generated locally on the CPU.', 'ok');
    } else {
      setImageGenStatus(
        IMAGE_MODEL_ID +
          ' is ready to download (~1.1 GB). First image generation also downloads it automatically.'
      );
    }
  } catch (error) {
    state.imageRuntimeAvailable = false;
    state.imageModelReady = false;
    setImageGenStatus(error.message, 'error');
  } finally {
    state.imageModelLoading = false;
    updateImageModelControls();
  }
}

async function downloadImageModel() {
  if (
    state.imageModelDownloading ||
    state.imageModelReady ||
    !state.imageRuntimeAvailable
  ) return;
  state.imageModelDownloading = true;
  updateImageModelControls();
  setImageGenStatus('Downloading ' + IMAGE_MODEL_ID + ' (~1.1 GB). This may take a while…');
  try {
    await runImageJob('/api/image/download', { method: 'POST' });
    state.imageModelReady = true;
    setImageGenStatus(IMAGE_MODEL_ID + ' downloaded and ready.', 'ok');
  } catch (error) {
    setImageGenStatus(error.message || 'Image model download failed.', 'error');
  } finally {
    state.imageModelDownloading = false;
    updateImageModelControls();
  }
}

function addGeneratedImage(prompt, imageUrl, model, existingUserMessage, pendingResponse) {
  const userMessage = existingUserMessage || {
    id: uid(),
    role: 'user',
    content: 'Generate an image: ' + prompt,
    attachments: [],
  };
  const assistantMessage = pendingResponse
    ? pendingResponse.message
    : {
        id: uid(),
        role: 'assistant',
        pending: false,
        error: null,
      };
  assistantMessage.content = 'Generated locally with ' + model + ' (512 × 512 pixels).';
  assistantMessage.model = 'Local image model · ' + model;
  assistantMessage.generatedImageUrl = imageUrl;
  assistantMessage.pending = false;
  assistantMessage.error = null;

  if (!existingUserMessage) state.messages.push(userMessage);
  if (!pendingResponse) state.messages.push(assistantMessage);
  updateChatTitle();
  refreshEmptyState();
  if (!existingUserMessage) els.messageList.appendChild(messageEl(userMessage));
  if (pendingResponse) {
    pendingResponse.element = replaceMessageEl(pendingResponse.element, assistantMessage);
  } else {
    els.messageList.appendChild(messageEl(assistantMessage));
  }
  saveMessages();
  scrollToBottom(true);
}

async function generateLocalImage(event) {
  event.preventDefault();
  if (state.imageGenerating) return;
  const prompt = els.imageGenPrompt.value.trim();
  const negativePrompt = els.imageGenNegative.value.trim();
  if (!prompt || prompt.length > 2000 || negativePrompt.length > 2000) {
    setImageGenStatus('Enter a prompt of up to 2000 characters.', 'error');
    return;
  }
  if (!state.imageRuntimeAvailable) {
    setImageGenStatus('The local image runtime is unavailable. Check the setup instructions.', 'error');
    return;
  }

  state.imageGenerating = true;
  updateSendDisabled();
  updateImageModelControls();
  setImageGenStatus(
    state.imageModelReady
      ? 'Generating a 512 × 512 image locally on the CPU…'
      : 'Downloading the image model (~1.1 GB), then generating locally on the CPU…'
  );

  try {
    const result = await runImageJob(
      '/api/image/generate',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ prompt, negative_prompt: negativePrompt }),
      },
      (progress) => setImageGenStatus(
        progress === 'busy'
          ? 'Waiting for the local image model to become available…'
          : 'Generating locally with Tiny-SD. This can take several minutes…'
      )
    );
    state.imageModelReady = true;
    addGeneratedImage(prompt, result.image_url, result.model);
    els.imageGenPrompt.value = '';
    els.imageGenNegative.value = '';
    setImageGenStatus('Image generated successfully.', 'ok');
    els.imageGenScrim.hidden = true;
    toast('Image generated locally.', 'ok');
  } catch (error) {
    setImageGenStatus(error.message || 'Image generation failed.', 'error');
  } finally {
    state.imageGenerating = false;
    updateImageModelControls();
    updateSendDisabled();
  }
}

async function generateLocalImageFromChat(prompt, userMessage) {
  state.imageGenerating = true;
  updateSendDisabled();
  updateImageModelControls();

  const assistantMessage = {
    id: uid(),
    role: 'assistant',
    content: 'Preparing the local image model…',
    model: 'Local image model · ' + IMAGE_MODEL_ID,
    pending: true,
    error: null,
  };
  state.messages.push(assistantMessage);
  const pendingResponse = {
    message: assistantMessage,
    element: messageEl(assistantMessage),
  };
  els.messageList.appendChild(pendingResponse.element);
  scrollToBottom(true);

  try {
    if (!prompt || prompt.length > 2000) {
      throw new Error('Image prompts must be between 1 and 2000 characters.');
    }
    assistantMessage.content = state.imageModelReady
      ? 'Generating a 512 × 512 image locally on the CPU…'
      : 'Downloading the image model (~1.1 GB), then generating locally on the CPU…';
    pendingResponse.element = replaceMessageEl(pendingResponse.element, assistantMessage);
    const result = await runImageJob(
      '/api/image/generate',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ prompt }),
      },
      (progress) => {
        const progressMessage = progress === 'busy'
          ? 'Waiting for the local image model to become available…'
          : 'Generating locally with Tiny-SD. This can take several minutes…';
        if (assistantMessage.content === progressMessage) return;
        assistantMessage.content = progressMessage;
        pendingResponse.element = replaceMessageEl(pendingResponse.element, assistantMessage);
      }
    );
    state.imageModelReady = true;
    addGeneratedImage(prompt, result.image_url, result.model, userMessage, pendingResponse);
    toast('Image generated locally.', 'ok');
  } catch (error) {
    assistantMessage.pending = false;
    assistantMessage.content = '';
    assistantMessage.error = error.message || 'Image generation failed.';
    pendingResponse.element = replaceMessageEl(pendingResponse.element, assistantMessage);
    saveMessages();
    scrollToBottom(true);
    toast('Image generation failed. See the message above.', 'error');
  } finally {
    state.imageGenerating = false;
    updateImageModelControls();
    updateSendDisabled();
  }
}

function renderOllamaCatalog() {
  const catalog = state.ollamaCatalog;
  els.ollamaCatalogResults.replaceChildren();

  if (!catalog.items.length && !catalog.loading) {
    const empty = document.createElement('p');
    empty.className = 'ollama-catalog-empty';
    empty.textContent = 'No local models matched this search.';
    els.ollamaCatalogResults.appendChild(empty);
  }

  for (const model of catalog.items) {
    const card = document.createElement('article');
    card.className = 'ollama-catalog-card';

    const heading = document.createElement('h3');
    heading.textContent = model.name;
    card.appendChild(heading);

    const description = document.createElement('p');
    description.textContent = model.description || 'No description provided by Ollama.';
    card.appendChild(description);

    if (model.sizes.length) {
      const sizeLabel = document.createElement('label');
      sizeLabel.className = 'ollama-catalog-size-label';
      sizeLabel.textContent = 'Model size';
      const sizeSelect = document.createElement('select');
      sizeSelect.className = 'ollama-catalog-size';
      sizeSelect.setAttribute('aria-label', 'Model size for ' + model.name);
      for (const size of model.sizes) {
        const option = document.createElement('option');
        option.value = model.id + ':' + size;
        option.textContent = model.id + ':' + size;
        sizeSelect.appendChild(option);
      }
      sizeLabel.appendChild(sizeSelect);
      card.appendChild(sizeLabel);
    }

    const actions = document.createElement('div');
    actions.className = 'ollama-catalog-actions';
    const sizeSelect = card.querySelector('.ollama-catalog-size');
    const downloadButton = document.createElement('button');
    downloadButton.type = 'button';
    downloadButton.className = 'btn btn-ghost btn-sm';
    const selectedModelTag = () =>
      sizeSelect ? sizeSelect.value : model.id + ':latest';
    const updateDownloadButton = () => {
      const modelTag = selectedModelTag();
      const isInstalled = state.models.some((installed) => installed.id === modelTag);
      downloadButton.textContent = state.deletingModel === modelTag
        ? 'Deleting…'
        : isInstalled ? 'Delete' : 'Download';
      downloadButton.classList.toggle('btn-danger', isInstalled);
      downloadButton.disabled = state.downloadingModel || Boolean(state.deletingModel);
    };
    if (sizeSelect) sizeSelect.addEventListener('change', updateDownloadButton);
    updateDownloadButton();
    downloadButton.addEventListener('click', () => {
      const modelTag = selectedModelTag();
      if (state.models.some((installed) => installed.id === modelTag)) {
        deleteOllamaModel(modelTag);
      } else {
        downloadOllamaModel(modelTag, true);
      }
    });
    actions.appendChild(downloadButton);

    const detailsLink = document.createElement('a');
    detailsLink.className = 'ollama-catalog-details';
    detailsLink.href =
      'https://ollama.com/library/' +
      model.id.split('/').map(encodeURIComponent).join('/');
    detailsLink.target = '_blank';
    detailsLink.rel = 'noopener noreferrer';
    detailsLink.textContent = 'Details';
    actions.appendChild(detailsLink);
    card.appendChild(actions);
    els.ollamaCatalogResults.appendChild(card);
  }

  els.ollamaCatalogMoreBtn.hidden = !catalog.hasMore;
  els.ollamaCatalogMoreBtn.disabled = catalog.loading;
  els.ollamaCatalogMoreBtn.textContent = catalog.loading
    ? 'Loading…'
    : 'Load more models';
}

async function loadOllamaCatalog(reset) {
  const catalog = state.ollamaCatalog;
  if (catalog.loading) return;
  if (reset) {
    catalog.query = els.ollamaCatalogQuery.value.trim();
    catalog.sort = els.ollamaCatalogSort.value;
    catalog.page = 1;
    catalog.hasMore = false;
    catalog.items = [];
  }
  catalog.loading = true;
  els.ollamaCatalogQuery.disabled = true;
  els.ollamaCatalogSort.disabled = true;
  els.ollamaCatalogForm.querySelector('button[type="submit"]').disabled = true;
  els.ollamaCatalogStatus.textContent = 'Loading Ollama model catalog…';
  renderOllamaCatalog();

  try {
    const params = new URLSearchParams({
      q: catalog.query,
      sort: catalog.sort,
      page: String(catalog.page),
    });
    const response = await fetch('/api/ollama/catalog?' + params.toString());
    const result = await response.json();
    if (!response.ok) {
      throw new Error(
        result && typeof result.error === 'string'
          ? result.error
          : 'Catalog request returned HTTP ' + response.status
      );
    }
    if (
      !result ||
      !Array.isArray(result.models) ||
      !Number.isInteger(result.page) ||
      typeof result.hasMore !== 'boolean'
    ) {
      throw new Error('Ollama returned an invalid catalog response.');
    }

    const newModels = result.models.filter(
      (model) =>
        model &&
        typeof model.id === 'string' &&
        typeof model.name === 'string' &&
        Array.isArray(model.sizes)
    );
    const existing = new Set(catalog.items.map((model) => model.id));
    catalog.items.push(...newModels.filter((model) => !existing.has(model.id)));
    catalog.page = result.page + 1;
    catalog.hasMore = result.hasMore;
    els.ollamaCatalogStatus.textContent = catalog.items.length
      ? 'Showing ' + catalog.items.length + ' model families from Ollama.'
      : 'No local models matched this search.';
  } catch (error) {
    els.ollamaCatalogStatus.textContent =
      location.protocol === 'file:'
        ? 'Start the app with `npm start` to browse the Ollama catalog.'
        : 'Could not load Ollama’s model catalog: ' + error.message;
    catalog.hasMore = false;
  } finally {
    catalog.loading = false;
    els.ollamaCatalogQuery.disabled = false;
    els.ollamaCatalogSort.disabled = false;
    els.ollamaCatalogForm.querySelector('button[type="submit"]').disabled = false;
    renderOllamaCatalog();
  }
}

async function downloadRecommendedModel() {
  return downloadOllamaModel(OLLAMA_RECOMMENDED_MODEL, false);
}

async function downloadOllamaModel(modelTag, confirmDownload) {
  if (state.provider !== 'ollama' || state.downloadingModel || state.deletingModel) return;
  if (confirmDownload && !window.confirm(
    'Download ' + modelTag + ' to this device? This model may use several GB of storage and network data.'
  )) return;

  state.downloadingModel = true;
  state.modelManagementStatus = '';
  state.downloadStatus = 'Connecting to Ollama to download ' + modelTag + '…';
  updateProviderUI();
  updateOllamaSetup();
  renderOllamaCatalog();

  try {
    const response = await fetch(OLLAMA_PULL_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelTag, stream: true }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(
        'Ollama returned HTTP ' + response.status + (detail ? ': ' + detail : '')
      );
    }
    if (!response.body) throw new Error('Ollama returned no download progress stream.');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let completed = false;
    const handleLine = (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      const update = JSON.parse(trimmed);
      if (!update || typeof update !== 'object') {
        throw new Error('Ollama returned invalid download progress.');
      }
      if (update.error) throw new Error(String(update.error));
      const status = String(update.status || 'Downloading model…');
      const percentage =
        Number.isFinite(update.completed) &&
        Number.isFinite(update.total) &&
        update.total > 0
          ? ' · ' + Math.floor((update.completed / update.total) * 100) + '%'
          : '';
      state.downloadStatus = status + percentage;
      if (status === 'success') completed = true;
      updateOllamaSetup();
      if (!els.ollamaCatalogScrim.hidden) {
        els.ollamaCatalogStatus.textContent = state.downloadStatus;
      }
    };

    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        handleLine(line);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) handleLine(buffer);
    if (!completed) throw new Error('Ollama ended the download without confirming success.');

    state.downloadStatus = 'Download complete. Refreshing the local model list…';
    updateOllamaSetup();
    await discoverModels({ force: true });
    if (state.models.some((model) => model.id === modelTag)) {
      state.downloadStatus = modelTag + ' installed and ready.';
    } else {
      state.downloadStatus =
        'Download finished, but ' + modelTag + ' was not found. Press Refresh to try again.';
    }
  } catch (error) {
    const message = error.name === 'TypeError'
      ? ollamaConnectionErrorMessage()
      : error.message;
    state.downloadStatus = 'Download failed: ' + message;
    toast(state.downloadStatus, 'error');
  } finally {
    state.downloadingModel = false;
    updateProviderUI();
    updateOllamaSetup();
    renderOllamaCatalog();
    if (!els.ollamaCatalogScrim.hidden) {
      els.ollamaCatalogStatus.textContent = state.downloadStatus;
    }
  }
}

async function deleteOllamaModel(modelTag) {
  if (
    state.provider !== 'ollama' ||
    state.downloadingModel ||
    state.deletingModel ||
    !state.models.some((model) => model.id === modelTag)
  ) return;
  if (!window.confirm(
    'Delete ' + modelTag + ' from this device? Its local model files will be removed. You can download it again later.'
  )) return;

  state.deletingModel = modelTag;
  state.modelManagementStatus = '';
  updateProviderUI();
  renderOllamaCatalog();

  try {
    const response = await fetch(OLLAMA_DELETE_URL, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: modelTag }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(
        'Ollama returned HTTP ' + response.status + (detail ? ': ' + detail : '')
      );
    }

    await discoverModels({ force: true });
    state.modelManagementStatus = modelTag + ' deleted from this device.';
    toast(modelTag + ' deleted from this device.');
  } catch (error) {
    state.modelManagementStatus = 'Delete failed: ' + error.message;
    toast(state.modelManagementStatus, 'error');
  } finally {
    state.deletingModel = '';
    updateProviderUI();
    renderOllamaCatalog();
  }
}

function isOllamaChatModel(model) {
  const name = String(model && (model.id || model.name) || '');
  if (/\bmcp\b/i.test(name)) return false;
  return !Array.isArray(model && model.capabilities) ||
    model.capabilities.includes('completion');
}

function isOllamaCodingModel(model) {
  return /coder|codellama|starcoder|codestral|codegemma|devstral/i.test(
    String(model && (model.id || model.name) || '')
  );
}

function isCodingRequest(text, attachments) {
  const codeFile = /\.(?:py|pyi|js|jsx|ts|tsx|java|c|cpp|h|hpp|rs|go|rb|php|sql|html|css|scss|sh|ps1)$/i;
  const hasCodeAttachment =
    Array.isArray(attachments) &&
    attachments.some((attachment) => attachment && codeFile.test(attachment.name || ''));
  if (hasCodeAttachment) return true;

  const request = String(text || '');
  const mentionsCode = /\b(?:code|coding|program|programming|script|function|class|bug|debug|refactor|syntax|compile|stack trace|python|javascript|typescript|java|c\+\+|rust|golang|sql|html|css|react|node|api|endpoint|codebase|repository|source file)\b/i.test(request);
  const asksForWork = /\b(?:write|create|build|implement|fix|debug|refactor|review|optimize|test|explain|complete|edit|modify|generate|convert|port)\b/i.test(request);
  return (
    (mentionsCode && asksForWork) ||
    /\b(?:code review|stack trace|syntax error|compile error|debugging|refactor|unit test|bug)\b/i.test(request) ||
    /\b(?:write|create|build|implement)\b.{0,80}\b(?:app|website|webpage|software|tool)\b/i.test(request)
  );
}

function autoCandidates(recentModels, requireVision, taskIntent) {
  const now = Date.now();
  const base = requireVision && state.provider !== 'ollama'
    ? state.models.filter((model) => model.vision)
    : state.models;
  const usable = state.provider === 'ollama'
    ? base.filter(isOllamaChatModel)
    : base;
  const available = usable.filter((model) => !(state.cooldown.get(model.id) > now));
  const pool = available.length ? available : usable;
  if (!pool.length) return [];

  const sorted = [...pool].sort((a, b) => {
    const scoreDifference = b.score - a.score;
    if (scoreDifference) return scoreDifference;

    if (state.provider === 'ollama') {
      const aIsCoder = isOllamaCodingModel(a);
      const bIsCoder = isOllamaCodingModel(b);
      const preferenceDifference = taskIntent === 'code'
        ? Number(bIsCoder) - Number(aIsCoder)
        : Number(aIsCoder) - Number(bIsCoder);
      if (preferenceDifference) return preferenceDifference;
    }

    return Number(recentModels.includes(a.id)) - Number(recentModels.includes(b.id));
  });

  return sorted.slice(0, MAX_AUTO_TRIES).map((model) => model.id);
}

function cooldownFor(status) {
  if (status === 404) return 10 * 60 * 1000;
  if (status === 402) return 5 * 60 * 1000;
  if (status === 429) return 90 * 1000;
  return 45 * 1000;
}

/* ------------------------------------------------------------------ */
/* attachments                                                         */
/* ------------------------------------------------------------------ */

function sanitizeAttachments(list) {
  if (!Array.isArray(list)) return [];
  const out = [];

  for (const raw of list.slice(0, MAX_ATTACHMENTS)) {
    if (!raw || typeof raw !== 'object') continue;
    const name = String(raw.name || 'attachment').slice(0, 120);

    if (raw.kind === 'image') {
      const dataUrl =
        typeof raw.dataUrl === 'string' && raw.dataUrl.startsWith('data:image/')
          ? raw.dataUrl
          : '';
      if (!dataUrl) continue;
      out.push({
        id: typeof raw.id === 'string' && raw.id ? raw.id : uid(),
        kind: 'image',
        name,
        mime: String(raw.mime || 'image/jpeg'),
        dataUrl,
      });
    } else if (raw.kind === 'text') {
      const text = typeof raw.text === 'string' ? raw.text.slice(0, 120000) : '';
      if (!text) continue;
      out.push({
        id: typeof raw.id === 'string' && raw.id ? raw.id : uid(),
        kind: 'text',
        name,
        mime: String(raw.mime || 'text/plain'),
        text,
      });
    }
  }

  return out;
}

function messageHasImage(message) {
  return Boolean(
    message &&
      Array.isArray(message.attachments) &&
      message.attachments.some((attachment) => attachment && attachment.kind === 'image')
  );
}

function conversationNeedsVision() {
  return state.messages.some(messageHasImage);
}

function attachmentTextBlock(attachments) {
  return attachments
    .filter((attachment) => attachment.kind === 'text')
    .map(
      (attachment) =>
        '--- Attached file: ' + attachment.name + ' ---\n' + attachment.text
    )
    .join('\n\n');
}

function buildUserContent(message, attachments) {
  const images = attachments.filter((attachment) => attachment.kind === 'image');
  let text = typeof message.content === 'string' ? message.content : '';
  const fileText = attachmentTextBlock(attachments);

  if (fileText) text += (text ? '\n\n' : '') + fileText;

  if (!images.length) return text;

  const parts = [
    { type: 'text', text: text || 'Please analyze the attached image.' },
  ];
  for (const image of images) {
    parts.push({ type: 'image_url', image_url: { url: image.dataUrl } });
  }
  return parts;
}

function renderUserBubble(bubble, message) {
  bubble.textContent = '';
  const attachments = sanitizeAttachments(message.attachments);

  if (attachments.length) {
    const wrap = document.createElement('div');
    wrap.className = 'bubble-attachments';

    for (const attachment of attachments) {
      if (attachment.kind === 'image') {
        const image = document.createElement('img');
        image.className = 'bubble-image';
        image.src = attachment.dataUrl;
        image.alt = attachment.name || 'Attached image';
        image.loading = 'lazy';
        wrap.appendChild(image);
      } else {
        const chip = document.createElement('div');
        chip.className = 'bubble-file';
        chip.innerHTML =
          '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
          '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"></path>' +
          '<path d="M14 3v5h5"></path></svg>';
        const name = document.createElement('span');
        name.textContent = attachment.name;
        chip.appendChild(name);
        wrap.appendChild(chip);
      }
    }

    bubble.appendChild(wrap);
  }

  if (message.content) {
    const text = document.createElement('div');
    text.className = 'bubble-text';
    text.textContent = message.content;
    bubble.appendChild(text);
  }

  if (!attachments.length && !message.content) bubble.textContent = '';
}

function renderDraftAttachments() {
  if (!els.attachmentTray) return;

  els.attachmentTray.innerHTML = '';
  els.attachmentTray.hidden =
    state.draftAttachments.length === 0 && !state.attachmentReading;

  if (state.attachmentReading) {
    const status = document.createElement('span');
    status.className = 'attachment-loading';
    status.setAttribute('role', 'status');
    status.textContent = 'Preparing files…';
    els.attachmentTray.appendChild(status);
  }

  for (const attachment of state.draftAttachments) {
    const chip = document.createElement('div');
    chip.className = 'attachment-chip';

    if (attachment.kind === 'image') {
      const image = document.createElement('img');
      image.src = attachment.dataUrl;
      image.alt = attachment.name || 'Attached image';
      chip.appendChild(image);
    } else {
      const icon = document.createElement('div');
      icon.className = 'attachment-file-icon';
      icon.innerHTML =
        '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"></path>' +
        '<path d="M14 3v5h5"></path></svg>';
      chip.appendChild(icon);
    }

    const info = document.createElement('div');
    info.className = 'attachment-info';

    const name = document.createElement('span');
    name.className = 'attachment-name';
    name.textContent = attachment.name;
    info.appendChild(name);

    const kind = document.createElement('span');
    kind.className = 'attachment-kind';
    kind.textContent =
      attachment.kind === 'image'
        ? 'Image'
        : (attachment.name.split('.').pop() || 'file').slice(0, 6).toUpperCase();
    info.appendChild(kind);
    chip.appendChild(info);

    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'attachment-remove';
    remove.dataset.id = attachment.id;
    remove.setAttribute('aria-label', 'Remove ' + attachment.name);
    remove.textContent = '×';
    chip.appendChild(remove);

    els.attachmentTray.appendChild(chip);
  }

  updateSendDisabled();
}

async function readImageAttachment(file) {
  const objectUrl = URL.createObjectURL(file);
  try {
    const image = await new Promise((resolve, reject) => {
      const element = new Image();
      element.onload = () => resolve(element);
      element.onerror = () => reject(new Error('Unsupported image'));
      element.src = objectUrl;
    });

    let width = image.naturalWidth || image.width;
    let height = image.naturalHeight || image.height;
    const scale = Math.min(1, IMAGE_MAX_SIDE / Math.max(width, height));
    width = Math.max(1, Math.round(width * scale));
    height = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Could not prepare image canvas');
    context.fillStyle = '#ffffff';
    context.fillRect(0, 0, width, height);
    context.drawImage(image, 0, 0, width, height);

    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        (result) => result ? resolve(result) : reject(new Error('Could not encode image')),
        'image/jpeg',
        0.86
      );
    });
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') resolve(reader.result);
        else reject(new Error('Could not read encoded image'));
      };
      reader.onerror = () => reject(reader.error || new Error('Could not read encoded image'));
      reader.readAsDataURL(blob);
    });

    return {
      id: uid(),
      kind: 'image',
      name: file.name || 'image.jpg',
      mime: 'image/jpeg',
      dataUrl,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function readTextAttachment(file) {
  const text = await file.text();
  return {
    id: uid(),
    kind: 'text',
    name: file.name || 'attachment.txt',
    mime: file.type || 'text/plain',
    text: text.slice(0, 120000),
  };
}

async function handleFiles(fileList) {
  if (state.streaming || state.attachmentReading) {
    toast(
      state.streaming
        ? 'Stop the current response before attaching files.'
        : 'Wait for the selected files to finish loading.',
      'error'
    );
    return;
  }

  const files = Array.from(fileList || []);
  if (!files.length) return;

  const availableSlots = MAX_ATTACHMENTS - state.draftAttachments.length;
  const selectedFiles = [];
  let warnedLimit = false;

  for (const file of files) {
    if (selectedFiles.length >= availableSlots) {
      if (!warnedLimit) {
        toast('You can attach up to ' + MAX_ATTACHMENTS + ' files at a time.', 'error');
        warnedLimit = true;
      }
      break;
    }

    const isImage =
      file.type.startsWith('image/') || /\.(png|jpe?g|webp|gif|bmp)$/i.test(file.name);
    const isText =
      TEXT_FILE.test(file.name) ||
      file.type.startsWith('text/') ||
      file.type === 'application/json';

    if (!isImage && !isText) {
      toast(file.name + ' is not a supported file type.', 'error');
      continue;
    }

    if (isImage && file.size > MAX_IMAGE_BYTES) {
      toast(file.name + ' is larger than 12 MB.', 'error');
      continue;
    }
    if (isText && file.size > MAX_TEXT_BYTES) {
      toast(file.name + ' is larger than 256 KB.', 'error');
      continue;
    }
    selectedFiles.push({ file, isImage });
  }

  if (!selectedFiles.length) return;

  state.attachmentReading = true;
  renderDraftAttachments();
  updateSendDisabled();
  const results = new Array(selectedFiles.length);
  const failures = [];
  let nextIndex = 0;
  const readNextFile = async () => {
    while (nextIndex < selectedFiles.length) {
      const index = nextIndex++;
      const selected = selectedFiles[index];
      try {
        results[index] = selected.isImage
          ? await readImageAttachment(selected.file)
          : await readTextAttachment(selected.file);
      } catch {
        failures.push(selected.file.name);
      }
    }
  };

  try {
    await Promise.all(
      Array.from(
        { length: Math.min(2, selectedFiles.length) },
        () => readNextFile()
      )
    );
    for (const attachment of results) {
      if (attachment) state.draftAttachments.push(attachment);
    }
  } finally {
    state.attachmentReading = false;
    renderDraftAttachments();
    if (results.some((attachment) => attachment && attachment.kind === 'image')) {
      ensureVisionSelection();
    }
    for (const name of failures) toast('Could not read ' + name + '.', 'error');
  }
}

function ensureVisionSelection() {
  if (state.provider === 'ollama') return;
  if (!state.draftAttachments.some((attachment) => attachment.kind === 'image')) return;
  if (!els.modelSelect || els.modelSelect.value === 'auto') return;

  const model = state.models.find((item) => item.id === els.modelSelect.value);
  if (model && !model.vision) {
    state.selected = 'auto';
    els.modelSelect.value = 'auto';
    store(LS.model, 'auto');
    toast('Switched to Auto so a vision-capable free model can read your image.', 'ok');
  }
}

/* ------------------------------------------------------------------ */
/* edit and resend                                                     */
/* ------------------------------------------------------------------ */

function setEditingUI() {
  if (els.editNote) els.editNote.hidden = !state.editingId;

  els.messageList.querySelectorAll('.msg').forEach((node) => {
    node.classList.toggle('editing', node.dataset.id === state.editingId);
  });
}

function startEditMessage(message) {
  if (!message || message.role !== 'user') return;

  if (state.streaming) {
    toast('Stop the current response before editing a message.', 'error');
    return;
  }

  if (state.editingId === message.id) {
    els.input.focus();
    return;
  }

  if (!state.editBackup) {
    state.editBackup = {
      text: els.input.value,
      attachments: sanitizeAttachments(state.draftAttachments),
    };
  }

  state.editingId = message.id;
  els.input.value = message.content || '';
  state.draftAttachments = sanitizeAttachments(message.attachments);

  renderDraftAttachments();
  if (state.draftAttachments.some((attachment) => attachment.kind === 'image')) {
    ensureVisionSelection();
  }
  autoGrow();
  updateSendDisabled();
  setEditingUI();

  const end = els.input.value.length;
  els.input.focus({ preventScroll: true });
  els.input.setSelectionRange(end, end);
}

function clearEditingState() {
  state.editingId = null;
  state.editBackup = null;
  if (els.editNote) els.editNote.hidden = true;
  els.messageList.querySelectorAll('.msg.editing').forEach((node) => {
    node.classList.remove('editing');
  });
}

function cancelEditing() {
  const backup = state.editBackup;
  clearEditingState();

  if (backup) {
    els.input.value = backup.text;
    state.draftAttachments = backup.attachments;
  } else {
    els.input.value = '';
    state.draftAttachments = [];
  }

  renderDraftAttachments();
  autoGrow();
  updateSendDisabled();
  els.input.focus({ preventScroll: true });
  const end = els.input.value.length;
  els.input.setSelectionRange(end, end);
}

/* ------------------------------------------------------------------ */
/* message rendering                                                   */
/* ------------------------------------------------------------------ */

function sanitizeGeneratedImageUrl(value) {
  if (typeof value !== 'string' || value.length > 2000) return '';
  try {
    const url = new URL(value, location.origin);
    if (
      url.origin === location.origin &&
      /^\/api\/image\/generated\/[a-f0-9]{32}\.png$/i.test(url.pathname)
    ) {
      return url.pathname;
    }
    if (
      !isLoopbackHost(url.hostname) ||
      (url.protocol !== 'http:' && url.protocol !== 'https:') ||
      url.pathname !== '/view' ||
      !url.searchParams.get('filename') ||
      (url.searchParams.get('type') || 'output') !== 'output'
    ) {
      return '';
    }
    return url.href;
  } catch {
    return '';
  }
}

function generatedImageFilename(value) {
  const safeUrl = sanitizeGeneratedImageUrl(value);
  if (!safeUrl) return 'rxaa-generated-image.png';
  const url = new URL(safeUrl, location.origin);
  const generatedFile = url.pathname.match(/\/([a-f0-9]{32}\.png)$/i);
  if (generatedFile) return 'rxaa-image-' + generatedFile[1];
  const filename = url.searchParams.get('filename');
  return filename && /^[a-z0-9._-]{1,160}$/i.test(filename)
    ? filename
    : 'rxaa-generated-image.png';
}

function openGeneratedImageViewer(value, trigger) {
  const imageUrl = sanitizeGeneratedImageUrl(value);
  if (!imageUrl) {
    toast('This generated image is no longer available.', 'error');
    return;
  }
  imageViewerTrigger = trigger;
  els.imageViewerImage.src = imageUrl;
  els.imageViewerDownload.href = imageUrl;
  els.imageViewerDownload.download = generatedImageFilename(imageUrl);
  els.imageViewerScrim.hidden = false;
  document.body.classList.add('image-viewer-open');
  requestAnimationFrame(() => els.closeImageViewerBtn.focus({ preventScroll: true }));
}

function closeGeneratedImageViewer() {
  if (els.imageViewerScrim.hidden) return;
  els.imageViewerScrim.hidden = true;
  els.imageViewerImage.removeAttribute('src');
  document.body.classList.remove('image-viewer-open');
  if (imageViewerTrigger && imageViewerTrigger.isConnected) {
    imageViewerTrigger.focus({ preventScroll: true });
  }
  imageViewerTrigger = null;
}

function fillBubble(bubble, message) {
  if (message.error) {
    bubble.classList.add('bubble-error');

    const partial = message.content && message.content.trim()
      ? renderMarkdown(message.content) + '<hr>'
      : '';

    bubble.innerHTML =
      partial +
      '<div class="err-title">⚠ ' +
      (message.content && message.content.trim() ? 'Response interrupted' : 'Request failed') +
      '</div><div class="err-body">' +
      esc(message.error) +
      '</div>';
    return;
  }

  bubble.classList.remove('bubble-error');

  if (message.role === 'user') {
    renderUserBubble(bubble, message);
    return;
  }

  if (message.pending && !message.content) {
    bubble.innerHTML =
      '<span class="typing" aria-label="Assistant is typing"><i></i><i></i><i></i></span>';
    return;
  }

  bubble.innerHTML =
    renderMarkdown(message.content) + (message.pending ? '<span class="caret"></span>' : '');
  const imageUrl = sanitizeGeneratedImageUrl(message.generatedImageUrl);
  if (imageUrl && !message.pending) {
    const image = document.createElement('img');
    image.className = 'generated-image';
    image.src = imageUrl;
    image.alt = 'Image generated locally with ' + (message.model || 'RXAA LLM');
    image.loading = 'lazy';
    const preview = document.createElement('button');
    preview.type = 'button';
    preview.className = 'generated-image-open';
    preview.dataset.imageView = 'true';
    preview.title = 'View image full screen';
    preview.setAttribute('aria-label', 'View generated image full screen');
    preview.appendChild(image);

    const imageActions = document.createElement('div');
    imageActions.className = 'generated-image-actions';
    const viewButton = document.createElement('button');
    viewButton.type = 'button';
    viewButton.className = 'btn btn-ghost btn-sm';
    viewButton.dataset.imageView = 'true';
    viewButton.textContent = 'View full screen';
    imageActions.appendChild(viewButton);

    const downloadLink = document.createElement('a');
    downloadLink.className = 'btn btn-ghost btn-sm';
    downloadLink.href = imageUrl;
    downloadLink.download = generatedImageFilename(imageUrl);
    downloadLink.textContent = 'Download image';
    imageActions.appendChild(downloadLink);

    const imageContent = document.createElement('div');
    imageContent.className = 'generated-image-content';
    imageContent.appendChild(preview);
    imageContent.appendChild(imageActions);
    bubble.prepend(imageContent);
  }
}

function messageEl(message) {
  const article = document.createElement('article');
  article.className = 'msg ' + (message.role === 'user' ? 'msg-user' : 'msg-assistant');
  article.dataset.id = message.id;

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  if (message.role === 'user') {
    meta.innerHTML = '<span class="msg-author">You</span>';
  } else {
    meta.innerHTML =
      '<span class="assistant-mark" aria-hidden="true">' +
      '<svg viewBox="0 0 24 24" width="14" height="14"><use href="#ai-mark"></use></svg></span>' +
      '<span class="msg-author">Rxaa LLM</span>' +
      '<span class="model-pill" title="' +
      esc(message.model || '') +
      '">' +
      esc(displayModelName(message.model)) +
      '</span>';
  }
  article.appendChild(meta);

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  fillBubble(bubble, message);
  article.appendChild(bubble);

  if (message.role === 'assistant' && !message.pending) {
    const foot = document.createElement('div');
    foot.className = 'msg-foot';

    if (message.content && message.content.trim()) {
      const copy = document.createElement('button');
      copy.type = 'button';
      copy.className = 'copy-btn';
      copy.innerHTML =
        '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
        '<rect x="9" y="9" width="11" height="11" rx="2"></rect>' +
        '<path d="M5 15V5a2 2 0 0 1 2-2h10"></path></svg>' +
        '<span>Copy</span>';
      foot.appendChild(copy);
    }

    if (foot.childNodes.length) article.appendChild(foot);
  }

  if (message.role === 'user' && !message.pending) {
    const foot = document.createElement('div');
    foot.className = 'msg-foot';

    const edit = document.createElement('button');
    edit.type = 'button';
    edit.className = 'edit-btn';
    edit.innerHTML =
      '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M12 20h9"></path>' +
      '<path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"></path></svg>' +
      '<span>Edit</span>';
    foot.appendChild(edit);
    article.appendChild(foot);
  }

  return article;
}

function replaceMessageEl(oldEl, message) {
  const fresh = messageEl(message);
  oldEl.replaceWith(fresh);
  return fresh;
}

function refreshEmptyState() {
  els.emptyState.hidden = state.messages.length > 0;
  els.messageList.hidden = state.messages.length === 0;
}

function renderAllMessages() {
  els.messageList.innerHTML = '';
  for (const message of state.messages) {
    els.messageList.appendChild(messageEl(message));
  }
  refreshEmptyState();
  updateChatTitle();
}

function updateChatTitle() {
  const chat = syncActiveChat();
  chat.title = deriveTitle(state.messages);
  renderChatList();
}

function isNearBottom(threshold) {
  const box = els.messages;
  return box.scrollHeight - box.scrollTop - box.clientHeight < (threshold || 120);
}

function scrollToBottom(force) {
  if (force || isNearBottom()) {
    els.messages.scrollTop = els.messages.scrollHeight;
  }
}

function scheduleBubbleUpdate(message, el) {
  if (rafMap.has(message)) return;
  const raf = requestAnimationFrame(() => {
    rafMap.delete(message);
    updateBubble(message, el);
  });
  rafMap.set(message, raf);
}

function cancelBubbleUpdate(message) {
  const raf = rafMap.get(message);
  if (raf) cancelAnimationFrame(raf);
  rafMap.delete(message);
}

function updateBubble(message, el) {
  const bubble = el.querySelector('.bubble');
  if (bubble) fillBubble(bubble, message);
  scrollToBottom(false);
}

function finalizeMessage(message, el) {
  cancelBubbleUpdate(message);
  message.pending = false;
  return replaceMessageEl(el, message);
}

/* ------------------------------------------------------------------ */
/* persistence                                                         */
/* ------------------------------------------------------------------ */

function makeChat(messages) {
  return {
    id: uid(),
    title: 'New chat',
    messages: messages || [],
    updatedAt: Date.now(),
  };
}

function normalizeMessage(message) {
  return {
    id: message.id || uid(),
    role: message.role,
    content: typeof message.content === 'string' ? message.content : '',
    model: message.model || null,
    error: message.error || null,
    attachments: sanitizeAttachments(message.attachments),
    generatedImageUrl: sanitizeGeneratedImageUrl(message.generatedImageUrl),
    pending: false,
  };
}

function deriveTitle(messages) {
  const firstUser = messages.find((message) => message.role === 'user');
  if (!firstUser) return 'New chat';

  const oneLine = String(firstUser.content || '').replace(/\s+/g, ' ').trim();
  if (oneLine) {
    return oneLine.length > 46 ? oneLine.slice(0, 46).trimEnd() + '…' : oneLine;
  }

  const attachments = sanitizeAttachments(firstUser.attachments);
  const image = attachments.find((attachment) => attachment.kind === 'image');
  const file = attachments[0];
  const name = (image || file || {}).name || '';
  if (!name) return 'New chat';
  const label = image ? 'Image · ' : 'File · ';
  const title = label + name;
  return title.length > 46 ? title.slice(0, 46).trimEnd() + '…' : title;
}

function normalizeChat(chat) {
  const messages = Array.isArray(chat.messages)
    ? chat.messages
        .filter(
          (message) =>
            message &&
            (message.role === 'user' || message.role === 'assistant') &&
            typeof message.content === 'string' &&
            (message.content.trim() ||
              (Array.isArray(message.attachments) && message.attachments.length > 0))
        )
        .map(normalizeMessage)
        .slice(-80)
    : [];

  const storedTitle =
    typeof chat.title === 'string' && chat.title.trim() ? chat.title.trim() : 'New chat';

  return {
    id: typeof chat.id === 'string' && chat.id ? chat.id : uid(),
    title: messages.some((message) => message.role === 'user')
      ? deriveTitle(messages)
      : storedTitle,
    messages,
    updatedAt: Number(chat.updatedAt) || Date.now(),
  };
}

function activeChat() {
  return state.chats.find((chat) => chat.id === state.activeChatId) || null;
}

function ensureChat() {
  let chat = activeChat();
  if (!chat) {
    chat = makeChat([]);
    state.chats.unshift(chat);
    state.activeChatId = chat.id;
  }
  return chat;
}

function syncActiveChat() {
  const chat = ensureChat();
  chat.messages = state.messages;
  return chat;
}

function saveChats() {
  const keep = state.chats
    .filter(
      (chat) =>
        chat.id === state.activeChatId ||
        chat.messages.some((message) => message.role === 'user')
    )
    .slice(0, 30)
    .map((chat) => ({
      id: chat.id,
      title: chat.title || 'New chat',
      updatedAt: chat.updatedAt || Date.now(),
      messages: chat.messages.slice(-80).map((message) => ({
        id: message.id,
        role: message.role,
        content: String(message.content || '').slice(0, 120000),
        model: message.model || null,
        generatedImageUrl: sanitizeGeneratedImageUrl(message.generatedImageUrl) || null,
        error: message.error || null,
        attachments: sanitizeAttachments(message.attachments),
      })),
    }));

  try {
    localStorage.setItem(LS.chats, JSON.stringify(keep));
  } catch {
    try {
      const lean = keep.map((chat) => ({
        ...chat,
        messages: chat.messages.slice(-20).map((message) => ({
          ...message,
          attachments: message.attachments.filter(
            (attachment) => attachment.kind === 'text'
          ),
        })),
      }));
      localStorage.setItem(LS.chats, JSON.stringify(lean));
    } catch {
      try {
        localStorage.setItem(
          LS.chats,
          JSON.stringify(
            keep.map((chat) => ({
              ...chat,
              messages: chat.messages
                .slice(-20)
                .map((message) => ({ ...message, attachments: [] })),
            }))
          )
        );
      } catch {
        /* give up silently */
      }
    }
  }

  store(LS.activeChat, state.activeChatId);
  removeStore(LS.legacyMessages);
}

function saveMessages() {
  const chat = syncActiveChat();
  chat.updatedAt = Date.now();
  chat.title = deriveTitle(state.messages) || chat.title || 'New chat';
  saveChats();
  renderChatList();
}

function renderChatList() {
  if (!els.chatList) return;

  const chats = state.chats
    .filter((chat) => chat.messages.some((message) => message.role === 'user'))
    .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))
    .slice(0, 30);

  els.chatList.innerHTML = '';

  if (!chats.length) {
    const empty = document.createElement('div');
    empty.className = 'chat-list-empty';
    empty.textContent = 'Your conversations will appear here.';
    els.chatList.appendChild(empty);
    return;
  }

  for (const chat of chats) {
    const row = document.createElement('div');
    row.className = 'chat-row' + (chat.id === state.activeChatId ? ' active' : '');

    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'chat-item' + (chat.id === state.activeChatId ? ' active' : '');
    button.textContent = chat.title || 'New chat';
    button.title = chat.title || 'New chat';
    button.addEventListener('click', () => switchChat(chat.id));
    row.appendChild(button);

    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'chat-delete';
    remove.title = 'Delete chat';
    remove.setAttribute('aria-label', 'Delete ' + (chat.title || 'chat'));
    remove.innerHTML =
      '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M3 6h18"></path>' +
      '<path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2"></path>' +
      '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>' +
      '<path d="M10 11v6"></path>' +
      '<path d="M14 11v6"></path></svg>';
    remove.addEventListener('click', (event) => {
      event.stopPropagation();
      deleteChat(chat.id);
    });
    row.appendChild(remove);

    els.chatList.appendChild(row);
  }
}

function deleteChat(id) {
  if (state.streaming) {
    toast('Stop the current response before deleting a chat.', 'error');
    return;
  }

  const index = state.chats.findIndex((chat) => chat.id === id);
  if (index === -1) return;

  if (state.activeChatId === id) syncActiveChat();
  const chat = state.chats[index];
  const wasActive = state.activeChatId === id;
  const snapshot = { index, chat, wasActive };
  let freshId = null;

  state.chats.splice(index, 1);

  if (wasActive) {
    if (state.editingId) cancelEditing();

    const next = state.chats
      .slice()
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))[0];

    if (next) {
      state.activeChatId = next.id;
      state.messages = next.messages;
    } else {
      const fresh = makeChat([]);
      state.chats.unshift(fresh);
      freshId = fresh.id;
      state.activeChatId = fresh.id;
      state.messages = fresh.messages;
    }

    store(LS.activeChat, state.activeChatId);
    renderAllMessages();
    scrollToBottom(true);
  }

  saveChats();
  renderChatList();

  toast('Chat deleted.', 'ok', {
    label: 'Undo',
    onClick: () => {
      if (freshId) {
        const fresh = state.chats.find((item) => item.id === freshId);
        const unused = !fresh || !fresh.messages.some((message) => message.role === 'user');
        if (unused) state.chats = state.chats.filter((item) => item.id !== freshId);
      }

      state.chats.splice(Math.min(snapshot.index, state.chats.length), 0, snapshot.chat);

      if (snapshot.wasActive) {
        state.activeChatId = snapshot.chat.id;
        state.messages = snapshot.chat.messages;
        store(LS.activeChat, snapshot.chat.id);
        renderAllMessages();
        scrollToBottom(true);
      }

      saveChats();
      renderChatList();
      toast('Chat restored.', 'ok');
    },
  });
}

function clearAllChats() {
  if (state.streaming) {
    toast('Stop the current response before deleting history.', 'error');
    return;
  }

  syncActiveChat();
  const snapshot = { chats: state.chats.slice(), activeId: state.activeChatId };

  clearEditingState();

  const fresh = makeChat([]);
  state.chats = [fresh];
  state.activeChatId = fresh.id;
  state.messages = fresh.messages;

  els.input.value = '';
  state.draftAttachments = [];
  renderDraftAttachments();
  autoGrow();
  updateSendDisabled();

  store(LS.activeChat, fresh.id);
  removeStore(LS.legacyMessages);
  saveChats();
  renderAllMessages();
  renderChatList();
  closeSettings();
  scrollToBottom(true);

  toast('Chat history deleted.', 'ok', {
    label: 'Undo',
    onClick: () => {
      state.chats = snapshot.chats;

      let active = state.chats.find((chat) => chat.id === snapshot.activeId);
      if (!active) active = state.chats[0];

      if (!active) {
        active = makeChat([]);
        state.chats = [active];
      }

      state.activeChatId = active.id;
      state.messages = active.messages;
      store(LS.activeChat, active.id);
      saveChats();
      renderAllMessages();
      renderChatList();
      scrollToBottom(true);
      toast('Chat history restored.', 'ok');
    },
  });
}

function switchChat(id) {
  if (state.streaming) {
    toast('Stop the current response before switching chats.', 'error');
    return;
  }

  const chat = state.chats.find((item) => item.id === id);
  if (!chat) return;

  if (chat.id === state.activeChatId) {
    closeSidebar();
    return;
  }

  if (state.editingId) cancelEditing();

  syncActiveChat();
  state.activeChatId = chat.id;
  state.messages = chat.messages;
  store(LS.activeChat, chat.id);

  renderAllMessages();
  renderChatList();
  closeSidebar();
  scrollToBottom(true);
  els.input.focus({ preventScroll: true });
}

function initChats() {
  const stored = loadJSON(LS.chats, null);

  if (Array.isArray(stored)) {
    state.chats = stored
      .filter((chat) => chat && typeof chat === 'object')
      .map(normalizeChat)
      .slice(0, 30);
  }

  if (!state.chats.length) {
    const legacy = loadJSON(LS.legacyMessages, []);
    if (Array.isArray(legacy) && legacy.length) {
      const messages = legacy
        .filter(
          (message) =>
            message &&
            (message.role === 'user' || message.role === 'assistant') &&
            typeof message.content === 'string'
        )
        .map(normalizeMessage)
        .slice(-80);
      if (messages.length) state.chats = [makeChat(messages)];
    }
  }

  let activeId = '';
  try {
    activeId = localStorage.getItem(LS.activeChat) || '';
  } catch {
    /* ignore */
  }

  let chat = state.chats.find((item) => item.id === activeId) || state.chats[0];
  if (!chat) {
    chat = makeChat([]);
    state.chats = [chat];
  }

  chat.title = deriveTitle(chat.messages) || chat.title;
  state.activeChatId = chat.id;
  state.messages = chat.messages;
  store(LS.activeChat, chat.id);
  removeStore(LS.legacyMessages);
}

/* ------------------------------------------------------------------ */
/* chat completion                                                     */
/* ------------------------------------------------------------------ */

function deltaText(delta) {
  if (!delta) return '';
  if (typeof delta.content === 'string') return delta.content;
  if (Array.isArray(delta.content)) {
    return delta.content
      .map((part) => (typeof part === 'string' ? part : part && part.text ? part.text : ''))
      .join('');
  }
  return '';
}

async function streamCompletion(options) {
  if (options.provider !== 'ollama' && options.provider !== 'groq') {
    throw new Error('Unsupported chat provider.');
  }

  const response = await fetch(options.provider === 'groq' ? GROQ_CHAT_URL : OLLAMA_CHAT_URL, {
    method: 'POST',
    headers: {
      ...(options.provider === 'ollama' ? { Authorization: 'Bearer ollama' } : {}),
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({
      model: options.model,
      messages: options.messages,
      temperature: options.temperature,
      stream: true,
    }),
    signal: options.signal,
  });

  if (!response.ok) {
    let detail = '';
    try {
      const raw = await response.text();
      try {
        const parsed = JSON.parse(raw);
        detail =
          (parsed && parsed.error && parsed.error.message) ||
          (parsed && typeof parsed.error === 'string' && parsed.error) ||
          (parsed && parsed.message) ||
          raw;
      } catch {
        detail = raw;
      }
    } catch {
      /* ignore body errors */
    }

    const error = new Error(detail || 'HTTP ' + response.status);
    error.status = response.status;
    throw error;
  }

  const contentType = response.headers.get('content-type') || '';

  if (!contentType.includes('text/event-stream')) {
    const payload = await response.json();
    if (payload && payload.error) {
      throw new Error(payload.error.message || 'Provider error');
    }
    const content = payload && payload.choices && payload.choices[0] &&
      payload.choices[0].message && payload.choices[0].message.content;
    if (!content) {
      const error = new Error('The model returned an empty response.');
      error.status = 502;
      throw error;
    }
    options.onDelta(content);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let full = '';

  const handleLine = (rawLine) => {
    const line = rawLine.replace(/\r$/, '');
    if (!line.startsWith('data:')) return;

    const data = line.slice(5).trim();
    if (!data || data === '[DONE]') return;

    let payload;
    try {
      payload = JSON.parse(data);
    } catch {
      return;
    }

    if (payload && payload.error) {
      throw new Error(payload.error.message || 'Provider error');
    }

    const choice = payload && payload.choices && payload.choices[0];
    const text = deltaText(choice && choice.delta);
    if (text) {
      full += text;
      options.onDelta(text);
    }
  };

  try {
    while (true) {
      const result = await reader.read();
      if (result.done) break;

      buffer += decoder.decode(result.value, { stream: true });

      let newline;
      while ((newline = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        handleLine(line);
      }
    }

    if (buffer.trim()) handleLine(buffer);
  } catch (streamError) {
    try {
      await reader.cancel();
    } catch {
      /* stream already closed */
    }
    throw streamError;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      /* lock already released */
    }
  }

  if (!full.trim()) {
    const error = new Error('The model returned an empty response.');
    error.status = 502;
    throw error;
  }
}

function buildPayload() {
  const messages = [];

  for (const message of state.messages) {
    if (!message || message.error) continue;

    if (message.role === 'assistant') {
      if (typeof message.content === 'string' && message.content.trim()) {
        messages.push({ role: 'assistant', content: message.content });
      }
      continue;
    }

    if (message.role !== 'user') continue;
    const content = typeof message.content === 'string' ? message.content : '';
    const attachments = sanitizeAttachments(message.attachments);
    if (!content.trim() && !attachments.length) continue;

    messages.push({ role: 'user', content: buildUserContent(message, attachments) });
  }

  return [{ role: 'system', content: SYSTEM_PROMPT }, ...messages];
}

function friendlyError(error, modelId) {
  const status = error.status;
  if (error.name === 'TypeError') {
    return state.provider === 'ollama'
      ? ollamaConnectionErrorMessage()
      : 'Could not reach the Groq service. Check the site connection and try again.';
  }
  if (state.provider === 'groq') {
    if (status === 429) return 'Groq is busy or rate-limited right now. Wait a moment and try again.';
    if (status >= 500) {
      return 'Groq returned an error (HTTP ' + status + '). Check the Groq service and try again.';
    }
    return (error.message || 'The Groq request failed.') +
      (status ? ' (HTTP ' + status + ')' : '');
  }
  if (status === 404) {
    return 'Ollama could not find ' + modelId + '. Pull the model with `ollama pull ' + modelId + '` and retry.';
  }
  if (status === 429) return 'Ollama is busy right now. Wait a moment and try again.';
  if (status === 502 && error.message) return error.message;
  if (status >= 500) {
    return 'Ollama returned an error (HTTP ' + status + '). Check the local Ollama service and try again.';
  }
  return (error.message || 'The local model request failed.') +
    (status ? ' (HTTP ' + status + ')' : '');
}

function imagePromptFromChatMessage(message) {
  const text = message.trim().replace(/\s+/g, ' ');
  const patterns = [
    /^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:create|generate|make)\s+(?:me\s+)?(?:an?\s+)?(?:image|picture|photo|illustration|artwork|drawing)(?:\s+(?:of|showing))?\s+(.+?)(?:\s+please)?[.!?]*$/i,
    /^(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:draw|paint|illustrate)\s+(?:me\s+)?(?:an?\s+)?(?:image|picture|photo|illustration|artwork|drawing)\s+(?:of\s+)?(.+?)(?:\s+please)?[.!?]*$/i,
  ];

  for (const pattern of patterns) {
    const match = text.match(pattern);
    if (match) {
      const prompt = match[1].trim().replace(/[\s,.!?]+$/, '');
      if (prompt && !/^(?:please|for me)$/i.test(prompt)) return prompt;
    }
  }
  return '';
}

function removeMessage(message) {
  const index = state.messages.findIndex((item) => item.id === message.id);
  if (index !== -1) state.messages.splice(index, 1);
}

function setStreamingLabel(text) {
  if (els.streamHint) els.streamHint.textContent = text;
}

async function sendMessage() {
  if (state.streaming || state.imageGenerating || state.attachmentReading) return;

  const text = els.input.value.trim();
  const attachments = sanitizeAttachments(state.draftAttachments);
  if (!text && !attachments.length) return;

  const editingId = state.editingId;
  const imagePrompt =
    !editingId && !attachments.length ? imagePromptFromChatMessage(text) : '';
  let editingIndex = -1;

  if (editingId) {
    editingIndex = state.messages.findIndex((message) => message.id === editingId);
    if (editingIndex === -1) {
      clearEditingState();
      toast('That message is no longer in this chat.', 'error');
      return;
    }
  }

  const contextMessages = editingId
    ? state.messages.slice(0, editingIndex)
    : state.messages;
  const needVision =
    attachments.some((attachment) => attachment.kind === 'image') ||
    contextMessages.some(messageHasImage);

  if (!imagePrompt && needVision && state.provider !== 'ollama') {
    if (!state.models.some((model) => model.vision)) {
      await discoverModels({ force: true });
    }

    const selected = els.modelSelect.value || 'auto';
    if (selected !== 'auto') {
      const model = state.models.find((item) => item.id === selected);
      if (model && !model.vision) {
        toast('That model cannot read images. Pick Auto or a model marked Vision.', 'error');
        return;
      }
    } else if (state.models.length && !state.models.some((model) => model.vision)) {
      toast('No Groq vision models are available right now. Try again later.', 'error');
      return;
    }
  }

  const userMessage = {
    id: editingId || uid(),
    role: 'user',
    content: text,
    attachments,
  };

  if (editingId) {
    state.messages = state.messages.slice(0, editingIndex);
    state.messages.push(userMessage);
    clearEditingState();
  } else {
    state.messages.push(userMessage);
  }

  state.draftAttachments = [];
  els.input.value = '';
  autoGrow();
  renderDraftAttachments();
  updateSendDisabled();
  updateChatTitle();
  refreshEmptyState();

  if (editingId) {
    renderAllMessages();
  } else {
    els.messageList.appendChild(messageEl(userMessage));
  }

  saveMessages();
  scrollToBottom(true);
  els.input.focus();

  if (imagePrompt) {
    await generateLocalImageFromChat(imagePrompt, userMessage);
    return;
  }

  await runCompletion(needVision);
}

async function runCompletion(needsVision) {
  let selected = els.modelSelect.value || 'auto';
  const selectedModel = state.models.find((model) => model.id === selected);
  if (state.provider === 'ollama' && selectedModel && !isOllamaChatModel(selectedModel)) {
    selected = 'auto';
    state.selected = 'auto';
    els.modelSelect.value = 'auto';
    store(LS.model, 'auto');
  }

  let latestUserMessage = null;
  for (let index = state.messages.length - 1; index >= 0; index--) {
    if (state.messages[index].role === 'user') {
      latestUserMessage = state.messages[index];
      break;
    }
  }
  const taskIntent = isCodingRequest(
    latestUserMessage && latestUserMessage.content,
    latestUserMessage && latestUserMessage.attachments
  ) ? 'code' : 'general';
  const needVision = Boolean(needsVision) || conversationNeedsVision();
  const recent = state.messages
    .filter((message) => message.role === 'assistant' && message.model)
    .slice(-2)
    .map((message) => message.model);

  if (needVision && state.provider !== 'ollama' && !state.models.some((model) => model.vision)) {
    await discoverModels({ force: true });
  }

  if (needVision && state.provider !== 'ollama' && selected !== 'auto') {
    const model = state.models.find((item) => item.id === selected);
    if (model && !model.vision) {
      toast(
        state.provider === 'ollama'
          ? 'The selected local model may not support images. Choose another installed model.'
          : 'The selected model cannot read images. Choose Auto or a Vision model.',
        'error'
      );
      return;
    }
  }

  let candidates;
  if (selected === 'auto') {
    candidates = autoCandidates(recent, needVision, taskIntent);
  } else {
    // A manual pick still gets a safety net: if it is busy, fall back to Auto.
    candidates = [
      selected,
      ...autoCandidates(recent, needVision, taskIntent).filter((id) => id !== selected),
    ];
  }

  if (!candidates.length) {
    await discoverModels({ force: true });
    candidates =
      selected === 'auto'
        ? autoCandidates(recent, needVision, taskIntent)
        : [selected, ...autoCandidates(recent, needVision, taskIntent).filter((id) => id !== selected)];
  }

  if (!candidates.length) {
    const onlyNonChatModels =
      state.provider === 'ollama' &&
      state.models.length > 0 &&
      state.models.every((model) => !isOllamaChatModel(model));
    toast(
      needVision
        ? state.provider === 'ollama'
          ? 'No local vision models are available. Choose an installed vision-capable model.'
          : 'No Groq vision models are available right now. Try again later.'
        : state.provider === 'ollama'
          ? onlyNonChatModels
            ? 'Auto needs a chat-capable model. Decision-only and MCP tool models cannot answer chat requests.'
            : 'No local models are available. Start Ollama and install a model, then refresh.'
          : 'No Groq models are available right now. Press refresh and try again.',
      'error'
    );
    return;
  }

  const controller = new AbortController();
  state.streaming = true;
  state.abort = controller;
  setStreamingUI(true);
  let failedAttempts = 0;
  let allAttemptsRateLimited = true;

  for (let index = 0; index < candidates.length; index++) {
    if (controller.signal.aborted) break;

    const modelId = candidates[index];
    const assistant = {
      id: uid(),
      role: 'assistant',
      content: '',
      model: modelId,
      pending: true,
      error: null,
    };

    state.messages.push(assistant);
    let el = messageEl(assistant);
    els.messageList.appendChild(el);
    refreshEmptyState();
    scrollToBottom(true);
    setStreamingLabel('Generating with ' + displayModelName(modelId) + '…');

    try {
      await streamCompletion({
        model: modelId,
        provider: state.provider,
        messages: buildPayload(),
        temperature: Number(els.temp.value) || 0.7,
        signal: controller.signal,
        onDelta: (delta) => {
          assistant.content += delta;
          scheduleBubbleUpdate(assistant, el);
        },
      });

      state.cooldown.delete(modelId);
      el = finalizeMessage(assistant, el);
      saveMessages();
      break;
    } catch (error) {
      const aborted = controller.signal.aborted || error.name === 'AbortError';

      if (aborted) {
        cancelBubbleUpdate(assistant);
        assistant.pending = false;

        if (!assistant.content.trim()) {
          removeMessage(assistant);
          el.remove();
        } else {
          el = finalizeMessage(assistant, el);
          saveMessages();
        }
        break;
      }

      failedAttempts += 1;
      if (error.status !== 429) {
        allAttemptsRateLimited = false;
      }

      const retryable =
        RETRYABLE_STATUS.has(error.status) ||
        (error.status == null && error.name !== 'TypeError');
      const canFailover =
        index < candidates.length - 1 &&
        retryable &&
        !assistant.content;

      if (canFailover) {
        const wasManual = selected !== 'auto';
        state.cooldown.set(modelId, Date.now() + cooldownFor(error.status));
        removeMessage(assistant);
        cancelBubbleUpdate(assistant);
        el.remove();

        if (wasManual) {
          selected = 'auto';
          state.selected = 'auto';
          if (els.modelSelect) els.modelSelect.value = 'auto';
          store(LS.model, 'auto');
        }

        const nextModel = candidates[index + 1];
        setStreamingLabel('Switching to ' + displayModelName(nextModel) + '…');

        toast(
          error.status === 429
            ? displayModelName(modelId) +
                ' is rate-limited — switching to ' +
                displayModelName(nextModel) +
                (wasManual ? ' (Auto).' : '.')
            : displayModelName(modelId) +
                ' failed — trying ' +
                displayModelName(nextModel) +
                (wasManual ? ' (Auto).' : '.'),
          'error'
        );

        await sleep(350);
        continue;
      }

      assistant.pending = false;
      assistant.error =
        error.status === 429 && allAttemptsRateLimited && failedAttempts > 1
          ? state.provider === 'ollama'
            ? 'All ' + failedAttempts + ' tried local models are busy right now. Wait a moment and retry.'
            : 'All ' +
              failedAttempts +
              ' tried free models are rate-limited right now. Wait a moment and retry, or refresh the model list.'
          : friendlyError(error, modelId);
      el = finalizeMessage(assistant, el);
      saveMessages();
      toast('Request failed — ' + (error.status ? 'HTTP ' + error.status : 'see the message above.'), 'error');
      break;
    }
  }

  state.streaming = false;
  state.abort = null;
  setStreamingUI(false);
  scrollToBottom(false);
}

function stopStreaming() {
  if (state.abort) {
    els.streamHint.textContent = 'Stopping…';
    state.abort.abort();
  }
}

/* ------------------------------------------------------------------ */
/* UI plumbing                                                         */
/* ------------------------------------------------------------------ */

function setStreamingUI(streaming) {
  els.composer.classList.toggle('is-streaming', streaming);
  els.attachBtn.disabled = streaming;
  els.sendBtn.setAttribute('aria-label', streaming ? 'Stop generating' : 'Send message');
  setStreamingLabel(streaming ? 'Generating…' : '');
  updateSendDisabled();
}

function updateSendDisabled() {
  const hasContent =
    Boolean(els.input.value.trim()) || state.draftAttachments.length > 0;
  els.sendBtn.disabled =
    state.imageGenerating ||
    state.attachmentReading ||
    (!state.streaming && !hasContent);
  if (els.attachBtn) {
    els.attachBtn.disabled =
      state.streaming || state.imageGenerating || state.attachmentReading;
  }
}

function autoGrow() {
  const input = els.input;
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 180) + 'px';
}

function openSidebar() {
  els.sidebar.classList.add('open');
  els.scrim.hidden = false;
  els.menuBtn.setAttribute('aria-expanded', 'true');
}

function closeSidebar() {
  els.sidebar.classList.remove('open');
  els.scrim.hidden = true;
  els.menuBtn.setAttribute('aria-expanded', 'false');
}

function openSettings() {
  if (!els.settingsScrim.hidden) return;
  els.settingsScrim.hidden = false;
  requestAnimationFrame(() => els.closeSettingsBtn.focus({ preventScroll: true }));
}

function closeSettings() {
  if (els.settingsScrim.hidden) return;
  els.settingsScrim.hidden = true;
  els.input.focus({ preventScroll: true });
}

function setGreeting() {
  const hour = new Date().getHours();
  let greeting = 'Good evening';
  if (hour >= 5 && hour < 12) greeting = 'Good morning';
  else if (hour >= 12 && hour < 18) greeting = 'Good afternoon';
  els.greeting.textContent = greeting;
}

function toast(message, kind, action) {
  clearTimeout(toastTimer);
  els.toast.innerHTML = '';

  const text = document.createElement('span');
  text.className = 'toast-text';
  text.textContent = message;
  els.toast.appendChild(text);

  if (action && action.label && typeof action.onClick === 'function') {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'toast-action';
    button.textContent = action.label;
    button.addEventListener(
      'click',
      () => {
        els.toast.className = 'toast';
        clearTimeout(toastTimer);
        action.onClick();
      },
      { once: true }
    );
    els.toast.appendChild(button);
  }

  els.toast.className = 'toast show' + (kind ? ' ' + kind : '');
  toastTimer = setTimeout(() => {
    els.toast.className = 'toast';
  }, action ? 7000 : 4200);
}

function updateProviderUI() {
  const groq = state.provider === 'groq';
  els.providerBadge.textContent = groq ? 'Groq' : 'Local';
  els.providerNote.textContent = groq
    ? 'Chat uses the Groq API through a server-side key and may consume your Groq account quota.'
    : OLLAMA_LOCAL_PROXY
      ? 'Chat uses this PC’s local Ollama. Image requests use the local image model.'
      : 'Chat and model management use Ollama on your PC. Image generation runs on the RXAA LLM host.';
  els.modelDescription.textContent = groq
    ? 'Chat responses are generated by Groq and billed or rate-limited according to your Groq account.'
    : 'Auto uses a general chat model for questions, a coder model for code, and the local image model for image requests.';

  for (const button of els.providerOptions.querySelectorAll('button[data-provider]')) {
    button.setAttribute('aria-pressed', String(button.dataset.provider === state.provider));
    button.hidden = false;
    button.disabled = state.downloadingModel || Boolean(state.deletingModel);
  }
  els.refreshBtn.title = groq ? 'Refresh Groq model access' : 'Refresh local Ollama models';
  if (els.autoBadge) {
    const text = els.autoBadge.querySelector('.auto-badge-text');
    if (text) {
      text.textContent = groq
        ? 'Auto selects an available Groq chat model'
        : 'Auto routes questions, code, and image requests to local tools';
    }
  }
  if (els.autoBtn) els.autoBtn.textContent = 'Use Auto';
  updateOllamaSetup();
}

function setProvider(provider) {
  if (!['ollama', 'groq'].includes(provider)) return;
  if (provider === state.provider) return;
  if (state.streaming) {
    toast('Stop the current response before changing AI mode.', 'error');
    return;
  }

  state.provider = provider;
  store(LS.provider, provider);
  state.downloadStatus = '';
  state.selected = 'auto';
  store(LS.model, 'auto');
  state.cooldown.clear();

  state.models = [];
  state.modelsAt = 0;
  state.ollamaReachable = null;

  updateProviderUI();
  renderModels();
  updateModelCounts();
  discoverModels({ force: true });
}

function updateTempUI() {
  els.tempValue.textContent = Number(els.temp.value).toFixed(1);
}

function newChat() {
  if (state.streaming) {
    toast('Stop the current response before starting a new chat.', 'error');
    return;
  }

  clearEditingState();
  const current = syncActiveChat();
  closeSidebar();

  if (!current.messages.some((message) => message.role === 'user')) {
    els.input.value = '';
    state.draftAttachments = [];
    renderDraftAttachments();
    autoGrow();
    updateSendDisabled();
    els.input.focus();
    return;
  }

  const chat = makeChat([]);
  state.chats.unshift(chat);
  state.activeChatId = chat.id;
  state.messages = chat.messages;
  store(LS.activeChat, chat.id);
  saveChats();

  els.input.value = '';
  state.draftAttachments = [];
  renderDraftAttachments();
  renderAllMessages();
  renderChatList();
  autoGrow();
  updateSendDisabled();
  setGreeting();
  els.input.focus();
}

/* ------------------------------------------------------------------ */
/* events                                                              */
/* ------------------------------------------------------------------ */

async function copyText(text) {
  if (!text) return false;

  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    /* fall back to a temporary textarea */
  }

  const helper = document.createElement('textarea');
  helper.value = text;
  helper.style.position = 'fixed';
  helper.style.opacity = '0';
  document.body.appendChild(helper);
  helper.select();

  try {
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    helper.remove();
  }
}

function bindEvents() {
  els.composer.addEventListener('submit', (event) => {
    event.preventDefault();
    if (state.streaming) {
      stopStreaming();
      return;
    }
    sendMessage();
  });

  els.input.addEventListener('input', () => {
    autoGrow();
    updateSendDisabled();
  });

  els.input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (state.streaming) return;
      sendMessage();
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      if (state.streaming) stopStreaming();
      else if (state.editingId) cancelEditing();
    }
  });

  els.suggestions.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-prompt]');
    if (!button) return;

    els.input.value = button.dataset.prompt || '';
    autoGrow();
    updateSendDisabled();

    els.input.focus();
    sendMessage();
  });

  els.messageList.addEventListener('click', async (event) => {
    const imageViewButton = event.target.closest('[data-image-view]');
    if (imageViewButton) {
      const article = imageViewButton.closest('.msg');
      const image = article && article.querySelector('.generated-image');
      if (image) openGeneratedImageViewer(image.src, imageViewButton);
      return;
    }

    const editButton = event.target.closest('.edit-btn');
    if (editButton) {
      const article = editButton.closest('.msg');
      const message = state.messages.find(
        (item) => item.id === (article && article.dataset.id)
      );
      if (message) startEditMessage(message);
      return;
    }

    const codeButton = event.target.closest('.code-copy');
    if (codeButton) {
      const block = codeButton.closest('.code-block');
      const code = block && block.querySelector('pre code');
      if (!code) return;

      const copied = await copyText(code.textContent || '');
      if (!copied) {
        toast('Could not copy the code.', 'error');
        return;
      }

      const label = codeButton.querySelector('.code-copy-label');
      codeButton.classList.add('copied');
      if (label) label.textContent = 'Copied';

      setTimeout(() => {
        if (!codeButton.isConnected) return;
        codeButton.classList.remove('copied');
        if (label) label.textContent = 'Copy';
      }, 1600);
      return;
    }

    const button = event.target.closest('.copy-btn');
    if (!button) return;

    const article = button.closest('.msg');
    const message = state.messages.find((item) => item.id === (article && article.dataset.id));
    if (!message || !message.content) return;

    const copied = await copyText(message.content);
    toast(copied ? 'Copied to clipboard.' : 'Could not copy this message.', copied ? 'ok' : 'error');
  });

  els.modelSelect.addEventListener('change', () => {
    const next = els.modelSelect.value || 'auto';
    const needsVision =
      state.draftAttachments.some((attachment) => attachment.kind === 'image') ||
      conversationNeedsVision();
    const model = state.models.find((item) => item.id === next);

    if (state.provider === 'ollama' && model && !isOllamaChatModel(model)) {
      state.selected = 'auto';
      els.modelSelect.value = 'auto';
      store(LS.model, 'auto');
      toast(
        model.capabilities && model.capabilities.includes('decision')
          ? 'This decision-only model cannot chat. Switched to Auto.'
          : 'This model does not support chat. Switched to Auto.',
        'error'
      );
      return;
    }

    if (needsVision && next !== 'auto' && model && !model.vision) {
      state.selected = 'auto';
      els.modelSelect.value = 'auto';
      store(LS.model, 'auto');
      toast('This chat has images — Auto keeps a vision-capable model.', 'error');
      return;
    }

    state.selected = next;
    store(LS.model, state.selected);
  });

  els.themeBtn.addEventListener('click', () => {
    const resolved = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
    applyTheme(resolved === 'dark' ? 'light' : 'dark', true);
  });

  els.themeOptions.addEventListener('click', (event) => {
    const button = event.target.closest('[data-theme-choice]');
    if (!button) return;
    applyTheme(button.dataset.themeChoice, true);
  });

  els.attachBtn.addEventListener('click', () => els.fileInput.click());
  els.imageGenBtn.addEventListener('click', openImageGenerator);
  els.closeImageGenBtn.addEventListener('click', closeImageGenerator);
  els.cancelImageGenBtn.addEventListener('click', closeImageGenerator);
  els.imageGenScrim.addEventListener('click', (event) => {
    if (event.target === els.imageGenScrim) closeImageGenerator();
  });
  els.imageGenForm.addEventListener('submit', generateLocalImage);
  els.refreshImageModelBtn.addEventListener('click', refreshImageModelStatus);
  els.downloadImageModelBtn.addEventListener('click', downloadImageModel);
  els.closeImageViewerBtn.addEventListener('click', closeGeneratedImageViewer);
  els.imageViewerScrim.addEventListener('click', (event) => {
    if (event.target === els.imageViewerScrim) closeGeneratedImageViewer();
  });

  els.fileInput.addEventListener('change', () => {
    const files = Array.from(els.fileInput.files || []);
    els.fileInput.value = '';
    handleFiles(files);
  });

  els.attachmentTray.addEventListener('click', (event) => {
    const button = event.target.closest('.attachment-remove');
    if (!button) return;
    state.draftAttachments = state.draftAttachments.filter(
      (attachment) => attachment.id !== button.dataset.id
    );
    renderDraftAttachments();
  });

  els.input.addEventListener('paste', (event) => {
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;

    const files = [];
    for (const item of items) {
      if (item.kind !== 'file') continue;
      const file = item.getAsFile();
      if (file) files.push(file);
    }

    if (files.length) {
      event.preventDefault();
      handleFiles(files);
    }
  });

  els.composer.addEventListener('dragover', (event) => {
    if (!event.dataTransfer || !Array.from(event.dataTransfer.types).includes('Files')) return;
    event.preventDefault();
    els.composer.classList.add('drop-target');
  });

  els.composer.addEventListener('dragleave', (event) => {
    if (els.composer.contains(event.relatedTarget)) return;
    els.composer.classList.remove('drop-target');
  });

  els.composer.addEventListener('drop', (event) => {
    if (!event.dataTransfer || !event.dataTransfer.files.length) return;
    event.preventDefault();
    els.composer.classList.remove('drop-target');
    handleFiles(event.dataTransfer.files);
  });

  els.refreshBtn.addEventListener('click', () => discoverModels({ force: true }));
  els.refreshModal.addEventListener('click', () => discoverModels({ force: true }));
  els.providerOptions.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-provider]');
    if (button) setProvider(button.dataset.provider);
  });
  els.ollamaBrowseBtn.addEventListener('click', openOllamaCatalog);
  if (els.retryOllamaBtn) {
    els.retryOllamaBtn.addEventListener('click', () => discoverModels({ force: true }));
  }
  if (els.copyOllamaOriginCommand) {
    els.copyOllamaOriginCommand.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(els.ollamaOriginCommand.textContent);
        toast('Ollama setup command copied.', 'ok');
      } catch {
        toast('Copy is unavailable. Select and copy the command above.', 'error');
      }
    });
  }
  els.closeOllamaCatalogBtn.addEventListener('click', closeOllamaCatalog);
  els.ollamaCatalogScrim.addEventListener('click', (event) => {
    if (event.target === els.ollamaCatalogScrim) closeOllamaCatalog();
  });
  els.ollamaCatalogForm.addEventListener('submit', (event) => {
    event.preventDefault();
    loadOllamaCatalog(true);
  });
  els.ollamaCatalogMoreBtn.addEventListener('click', () => loadOllamaCatalog(false));
  if (els.downloadModelBtn) {
    els.downloadModelBtn.addEventListener('click', downloadRecommendedModel);
  }
  if (els.clearHistoryBtn) els.clearHistoryBtn.addEventListener('click', clearAllChats);

  els.menuBtn.addEventListener('click', () => {
    if (els.sidebar.classList.contains('open')) closeSidebar();
    else openSidebar();
  });
  els.sidebarClose.addEventListener('click', closeSidebar);
  els.scrim.addEventListener('click', closeSidebar);

  els.openSettingsBtn.addEventListener('click', () => {
    closeSidebar();
    openSettings();
  });
  els.closeSettingsBtn.addEventListener('click', closeSettings);
  els.settingsScrim.addEventListener('click', (event) => {
    if (event.target === els.settingsScrim) closeSettings();
  });

  window.addEventListener('resize', () => {
    if (window.innerWidth > 900) closeSidebar();
  });

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (!els.imageViewerScrim.hidden) {
      event.preventDefault();
      closeGeneratedImageViewer();
      return;
    }
    if (!els.imageGenScrim.hidden) {
      event.preventDefault();
      closeImageGenerator();
      return;
    }
    if (!els.ollamaCatalogScrim.hidden) {
      event.preventDefault();
      closeOllamaCatalog();
      return;
    }
    if (!els.settingsScrim.hidden) {
      event.preventDefault();
      closeSettings();
      return;
    }
    if (els.sidebar.classList.contains('open')) {
      event.preventDefault();
      closeSidebar();
    }
  });

  els.newChatBtn.addEventListener('click', newChat);
  els.brandHome.addEventListener('click', newChat);
  if (els.cancelEdit) els.cancelEdit.addEventListener('click', cancelEditing);

  els.temp.addEventListener('input', () => {
    updateTempUI();
    store(LS.temp, els.temp.value);
  });
}

/* ------------------------------------------------------------------ */
/* boot                                                                */
/* ------------------------------------------------------------------ */

function init() {
  try {
    const savedProvider = localStorage.getItem(LS.provider);
    state.provider = ['ollama', 'groq'].includes(savedProvider)
      ? savedProvider
      : OLLAMA_LOCAL_PROXY ? 'ollama' : 'groq';
    store(LS.provider, state.provider);
  } catch {
    state.provider = OLLAMA_LOCAL_PROXY ? 'ollama' : 'groq';
  }
  removeStore('fmai.key');

  initTheme();
  initAutoJoin();
  initVoiceInput();
  bindEvents();
  updateProviderUI();

  state.selected = (() => {
    try {
      return localStorage.getItem(LS.model) || 'auto';
    } catch {
      return 'auto';
    }
  })();

  const savedTemp = (() => {
    try {
      return parseFloat(localStorage.getItem(LS.temp));
    } catch {
      return NaN;
    }
  })();
  if (Number.isFinite(savedTemp)) els.temp.value = String(savedTemp);
  updateTempUI();
  store(LS.temp, els.temp.value);

  state.models = [];
  state.modelsAt = 0;

  initChats();
  setGreeting();

  renderAllMessages();
  renderChatList();
  renderDraftAttachments();
  renderModels();
  updateModelCounts();
  updateSendDisabled();
  autoGrow();

  if (state.messages.length) scrollToBottom(true);

  discoverModels();
}

init();
