(() => {
  const API_URL = '../backend/api.php';
  const STORAGE_KEY = 'coderstation_history_v1';

  const state = {
    device: 'gpu',
    gpuSupported: null,
    history: [],
    abortController: null,
  };

  const els = {
    sidebar: document.getElementById('sidebar'),
    menuBtn: document.getElementById('menuBtn'),
    stDaemon: document.getElementById('stDaemon'),
    stModel: document.getElementById('stModel'),
    stCuda: document.getElementById('stCuda'),
    stVulkan: document.getElementById('stVulkan'),
    btnCpu: document.getElementById('btnCpu'),
    btnGpu: document.getElementById('btnGpu'),
    gpuNote: document.getElementById('gpuNote'),
    unloadBtn: document.getElementById('unloadBtn'),
    clearBtn: document.getElementById('clearBtn'),
    messages: document.getElementById('messages'),
    liveStatus: document.getElementById('liveStatus'),
    chatForm: document.getElementById('chatForm'),
    promptInput: document.getElementById('promptInput'),
    sendBtn: document.getElementById('sendBtn'),
  };

  function loadHistory() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (Array.isArray(saved)) state.history = saved;
    } catch {
      // Ignore corrupted storage
    }
  }

  function saveHistory() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history));
    } catch {
      // Ignore storage quota errors
    }
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatInlineMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return html.replace(/\n/g, '<br>');
  }

  function renderMarkdownInto(container, text) {
    container.innerHTML = '';
    const fenceRegex = /```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g;
    let lastIndex = 0;
    let match;

    while ((match = fenceRegex.exec(text)) !== null) {
      const before = text.slice(lastIndex, match.index);
      if (before.trim()) {
        const p = document.createElement('p');
        p.innerHTML = formatInlineMarkdown(before.trim());
        container.appendChild(p);
      }

      const lang = match[1] || 'code';
      const codeText = match[2].replace(/\n$/, '');

      const block = document.createElement('div');
      block.className = 'code-block';

      const header = document.createElement('div');
      header.className = 'code-header';
      const langSpan = document.createElement('span');
      langSpan.textContent = lang;
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'code-copy-btn';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', () => {
        navigator.clipboard?.writeText(codeText);
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1500);
      });
      header.appendChild(langSpan);
      header.appendChild(copyBtn);

      const pre = document.createElement('pre');
      const code = document.createElement('code');
      code.textContent = codeText;
      pre.appendChild(code);

      block.appendChild(header);
      block.appendChild(pre);
      container.appendChild(block);

      lastIndex = fenceRegex.lastIndex;
    }

    const tail = text.slice(lastIndex);
    if (tail.trim()) {
      const paragraphs = tail.trim().split(/\n{2,}/);
      for (const para of paragraphs) {
        const p = document.createElement('p');
        p.innerHTML = formatInlineMarkdown(para);
        container.appendChild(p);
      }
    }
  }

  function renderAssistantContent(el, rawText, metaText = '') {
    const thinkMatch = rawText.match(/^<think>([\s\S]*?)(?:<\/think>([\s\S]*))?$/);
    el.innerHTML = '';

    let answerText = rawText;
    if (thinkMatch) {
      const details = document.createElement('details');
      details.className = 'think-box';
      const summary = document.createElement('summary');
      summary.textContent = thinkMatch[2] !== undefined ? 'Thought process' : 'Thinking...';
      const thinkBody = document.createElement('div');
      thinkBody.textContent = thinkMatch[1].trim();
      details.appendChild(summary);
      details.appendChild(thinkBody);
      el.appendChild(details);
      answerText = thinkMatch[2] !== undefined ? thinkMatch[2].trimStart() : '';
    }

    if (answerText) {
      const body = document.createElement('div');
      body.className = 'msg-body';
      renderMarkdownInto(body, answerText);
      el.appendChild(body);
    }

    if (metaText || answerText) {
      const footer = document.createElement('div');
      footer.className = 'msg-footer';

      const metaSpan = document.createElement('span');
      metaSpan.textContent = metaText;
      footer.appendChild(metaSpan);

      if (answerText) {
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'msg-copy-btn';
        copyBtn.textContent = 'Copy';
        copyBtn.addEventListener('click', () => {
          navigator.clipboard?.writeText(answerText);
          copyBtn.textContent = 'Copied!';
          setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1500);
        });
        footer.appendChild(copyBtn);
      }

      el.appendChild(footer);
    }

    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function appendMessage(role, text = '') {
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    if (role === 'assistant' && text && text !== '...') {
      renderAssistantContent(div, text);
    } else {
      div.textContent = text;
    }
    els.messages.appendChild(div);
    els.messages.scrollTop = els.messages.scrollHeight;
    return div;
  }

  function renderWelcomeHero() {
    els.messages.innerHTML = `
      <div class="welcome-hero" id="welcomeHero">
        <div class="welcome-logo-wrap">
          <img src="images/coderstation.png" alt="CODERSTATION Logo" class="welcome-logo" />
        </div>
        <h1 class="welcome-title">Welcome to <span class="welcome-brand">CODERSTATION</span></h1>
        <p class="welcome-desc">
          Your intelligent, fully offline AI assistant for coding, problem-solving, and everyday productivity.
          Powered by a native PHP-based inference engine, it delivers fast, reliable, and context-aware responses directly on your local machine.
          Enjoy private, secure, and efficient AI processing with no cloud dependency, no internet connection required, and complete control over your data.
        </p>
        <div class="welcome-pills">
          <span class="welcome-pill">🔒 100% Private &amp; Offline</span>
          <span class="welcome-pill">⚡ Fast Local Inference</span>
          <span class="welcome-pill">💻 Code &amp; Debugging Help</span>
          <span class="welcome-pill">✨ Smart Concise Answers</span>
        </div>
      </div>
    `;
  }

  function renderInitialMessages() {
    els.messages.innerHTML = '';
    if (state.history.length === 0) {
      renderWelcomeHero();
      return;
    }
    for (const msg of state.history) {
      appendMessage(msg.role, msg.content);
    }
  }

  function setDevice(dev) {
    state.device = dev;
    els.btnCpu.classList.toggle('active', dev === 'cpu');
    els.btnGpu.classList.toggle('active', dev === 'gpu');
    els.gpuNote.style.display = (dev === 'gpu' && state.gpuSupported === false) ? 'block' : 'none';
  }

  function autoResizeTextarea() {
    els.promptInput.style.height = 'auto';
    els.promptInput.style.height = Math.min(els.promptInput.scrollHeight, 180) + 'px';
  }

  function formatIdle(sec) {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return m > 0 ? `${m}m ${s}s` : `${s}s`;
  }

  async function checkStatus() {
    try {
      const res = await fetch(`${API_URL}?action=status`, { cache: 'no-store' });
      const data = await res.json();
      state.gpuSupported = Boolean(data.gpu_supported);
      els.gpuNote.style.display = (state.device === 'gpu' && state.gpuSupported === false) ? 'block' : 'none';

      els.stDaemon.innerHTML = data.daemon_running
        ? '<span class="dot ok"></span>Running'
        : '<span class="dot warn"></span>Idle';

      if (!data.model_exists || !data.dlls_exist) {
        els.stModel.innerHTML = '<span class="dot err"></span>Missing';
      } else if (data.model_loaded) {
        const backend = (data.active_backend || 'gpu').toUpperCase();
        const ttl = data.idle_remaining > 0 ? ` • ${formatIdle(data.idle_remaining)}` : '';
        els.stModel.innerHTML = `<span class="dot ok"></span>Loaded (${backend}${ttl})`;
      } else if (data.daemon_running) {
        els.stModel.innerHTML = '<span class="dot warn"></span>Loading...';
      } else {
        els.stModel.innerHTML = '<span class="dot warn"></span>Unloaded';
      }

      els.stCuda.innerHTML = data.backends?.cuda
        ? '<span class="dot ok"></span>Found'
        : '<span class="dot warn"></span>Missing';
      els.stVulkan.innerHTML = data.backends?.vulkan
        ? '<span class="dot ok"></span>Found'
        : '<span class="dot warn"></span>Missing';
    } catch {
      els.stDaemon.innerHTML = '<span class="dot err"></span>Offline';
    }
  }

  els.menuBtn.addEventListener('click', () => {
    els.sidebar.classList.toggle('collapsed');
  });

  els.btnCpu.addEventListener('click', () => setDevice('cpu'));
  els.btnGpu.addEventListener('click', () => setDevice('gpu'));

  els.promptInput.addEventListener('input', autoResizeTextarea);

  els.unloadBtn.addEventListener('click', async () => {
    if (state.abortController) {
      state.abortController.abort();
    }
    els.unloadBtn.disabled = true;
    els.liveStatus.textContent = 'Unloading model...';
    try {
      const res = await fetch(`${API_URL}?action=unload`, { method: 'POST' });
      const data = await res.json();
      els.liveStatus.textContent = data.message || 'Model unloaded';
      await checkStatus();
    } catch {
      els.liveStatus.textContent = 'Unload failed';
    } finally {
      els.unloadBtn.disabled = false;
    }
  });

  els.clearBtn.addEventListener('click', () => {
    state.history = [];
    saveHistory();
    renderWelcomeHero();
  });

  els.promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  els.chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    if (state.abortController) {
      state.abortController.abort();
      return;
    }

    const text = els.promptInput.value.trim();
    if (!text) return;

    const welcomeEl = document.getElementById('welcomeHero');
    if (welcomeEl) welcomeEl.remove();

    els.promptInput.value = '';
    autoResizeTextarea();
    appendMessage('user', text);

    const assistantEl = appendMessage('assistant', '...');
    const messages = [...state.history, { role: 'user', content: text }];

    state.abortController = new AbortController();
    els.sendBtn.textContent = 'Stop';
    els.sendBtn.classList.add('stop');
    els.liveStatus.textContent = 'Connecting...';

    let fullReply = '';
    let metaInfo = null;

    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: state.abortController.signal,
        body: JSON.stringify({
          messages,
          device: state.device,
        }),
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let currentEvent = 'message';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
          if (line.startsWith('event:')) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            const jsonStr = line.slice(5).trim();
            if (!jsonStr) continue;
            const data = JSON.parse(jsonStr);

            if (currentEvent === 'status') {
              els.liveStatus.textContent = data.message;
            } else if (currentEvent === 'meta') {
              metaInfo = data;
              const mode = data.using_gpu
                ? `${(data.active_backend || 'gpu').toUpperCase()} (${data.gpu_layers} layers)`
                : `CPU (${data.threads} threads)`;
              els.liveStatus.textContent = `Running on ${mode}`;
            } else if (currentEvent === 'token') {
              fullReply += data.text;
              renderAssistantContent(assistantEl, fullReply);
            } else if (currentEvent === 'done') {
              const mode = metaInfo?.using_gpu
                ? `${(metaInfo.active_backend || 'gpu').toUpperCase()} (${metaInfo.gpu_layers}L)`
                : `CPU (${metaInfo?.threads ?? '?'}T)`;
              const summary = `${mode} • ${data.tokens} tokens • ${data.tokens_per_sec} tok/s • ${data.gen_seconds}s`;
              renderAssistantContent(assistantEl, fullReply, summary);
              els.liveStatus.textContent = 'Ready';
            } else if (currentEvent === 'error') {
              assistantEl.className = 'msg error';
              assistantEl.textContent = 'Error: ' + data.message;
              els.liveStatus.textContent = 'Error';
            }
          }
        }
      }

      if (fullReply) {
        state.history.push({ role: 'user', content: text });
        state.history.push({ role: 'assistant', content: fullReply });
        saveHistory();
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        els.liveStatus.textContent = 'Stopped';
      } else {
        assistantEl.className = 'msg error';
        assistantEl.textContent = 'Request failed: ' + err.message;
        els.liveStatus.textContent = 'Error';
      }
    } finally {
      state.abortController = null;
      els.sendBtn.textContent = 'Send';
      els.sendBtn.classList.remove('stop');
      checkStatus();
    }
  });

  loadHistory();
  renderInitialMessages();
  checkStatus();
  setInterval(checkStatus, 3000);
})();
