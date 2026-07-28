(function() {
  if (window.__POINTY_EMBED_LOADED__) return;
  window.__POINTY_EMBED_LOADED__ = true;

  // Dynamically inject CSS stylesheet for CSP compliance
  const scriptTag = document.currentScript;
  const cspNonce = (scriptTag && scriptTag.getAttribute('data-nonce')) || null;
  const apiEndpointTemp = (scriptTag && scriptTag.getAttribute('data-api')) || 'https://devtools-studio.site/pointy/api/feedback';
  const apiBaseTemp = apiEndpointTemp.replace(/\/api\/feedback\/?$/, '');
  
  // Inject CSS if not already loaded
  if (!document.getElementById('pointy-embed-styles')) {
    const link = document.createElement('link');
    link.id = 'pointy-embed-styles';
    link.rel = 'stylesheet';
    link.href = `${apiBaseTemp}/static/pointy-embed.css`;
    if (cspNonce) link.setAttribute('nonce', cspNonce);
    document.head.appendChild(link);
  }

  // 1. Intercept ALL JS Console Activity (Log, Info, Warn, Error, Exceptions)
  window.__POINTY_CONSOLE_LOGS__ = [
    `[Init] Pointy QA Session initialized on route '${window.location.pathname || '/'}'`,
    `[Info] Viewport: ${window.innerWidth}x${window.innerHeight} (DPR: ${window.devicePixelRatio || 1}x, ${navigator.platform || 'Browser'})`
  ];
  window.__POINTY_NETWORK_ERRORS__ = [];

  function _formatLogArg(a) {
    if (typeof a === 'object' && a !== null) {
      try { return JSON.stringify(a); } catch(e) { return String(a); }
    }
    return String(a);
  }

  const _origLog = console.log;
  const _origWarn = console.warn;
  const _origInfo = console.info;
  const _origError = console.error;

  console.log = function(...args) {
    window.__POINTY_CONSOLE_LOGS__.push("[Log] " + args.map(_formatLogArg).join(" "));
    if (window.__POINTY_CONSOLE_LOGS__.length > 15) window.__POINTY_CONSOLE_LOGS__.shift();
    _origLog.apply(console, args);
  };
  console.warn = function(...args) {
    window.__POINTY_CONSOLE_LOGS__.push("[Warn] " + args.map(_formatLogArg).join(" "));
    if (window.__POINTY_CONSOLE_LOGS__.length > 15) window.__POINTY_CONSOLE_LOGS__.shift();
    _origWarn.apply(console, args);
  };
  console.info = function(...args) {
    window.__POINTY_CONSOLE_LOGS__.push("[Info] " + args.map(_formatLogArg).join(" "));
    if (window.__POINTY_CONSOLE_LOGS__.length > 15) window.__POINTY_CONSOLE_LOGS__.shift();
    _origInfo.apply(console, args);
  };
  console.error = function(...args) {
    window.__POINTY_CONSOLE_LOGS__.push("[Error] " + args.map(_formatLogArg).join(" "));
    if (window.__POINTY_CONSOLE_LOGS__.length > 15) window.__POINTY_CONSOLE_LOGS__.shift();
    _origError.apply(console, args);
  };
  window.addEventListener('error', function(e) {
    window.__POINTY_CONSOLE_LOGS__.push(`[Uncaught] ${e.message} at ${e.filename}:${e.lineno}`);
    if (window.__POINTY_CONSOLE_LOGS__.length > 15) window.__POINTY_CONSOLE_LOGS__.shift();
  });
  window.addEventListener('unhandledrejection', function(e) {
    const msg = e.reason ? (e.reason.message || String(e.reason)) : 'Unhandled Promise Rejection';
    window.__POINTY_CONSOLE_LOGS__.push(`[UnhandledPromise] ${msg}`);
    if (window.__POINTY_CONSOLE_LOGS__.length > 15) window.__POINTY_CONSOLE_LOGS__.shift();
  });

  // 1b. Intercept Network Failures (XHR + fetch)
  // -- XHR patch --
  const _origXHROpen = XMLHttpRequest.prototype.open;
  const _origXHRSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function(method, url) {
    this.__pointy_method = method;
    this.__pointy_url = url;
    return _origXHROpen.apply(this, arguments);
  };
  XMLHttpRequest.prototype.send = function() {
    this.addEventListener('load', function() {
      if (this.status >= 400) {
        const entry = `[Network] ${this.__pointy_method} ${this.__pointy_url} → ${this.status} ${this.statusText}`;
        window.__POINTY_NETWORK_ERRORS__.push(entry);
        if (window.__POINTY_NETWORK_ERRORS__.length > 10) window.__POINTY_NETWORK_ERRORS__.shift();
      }
    });
    this.addEventListener('error', function() {
      const entry = `[Network] ${this.__pointy_method} ${this.__pointy_url} → ERR_CONNECTION_FAILED`;
      window.__POINTY_NETWORK_ERRORS__.push(entry);
      if (window.__POINTY_NETWORK_ERRORS__.length > 10) window.__POINTY_NETWORK_ERRORS__.shift();
    });
    return _origXHRSend.apply(this, arguments);
  };
  // -- fetch patch --
  const _origFetch = window.fetch;
  window.fetch = function(input, init) {
    const method = (init && init.method) ? init.method.toUpperCase() : 'GET';
    const url = typeof input === 'string' ? input : (input.url || String(input));
    return _origFetch.apply(this, arguments).then(res => {
      if (!res.ok && res.status >= 400 && !url.includes('/api/feedback')) {
        const entry = `[Network] ${method} ${url} → ${res.status} ${res.statusText}`;
        window.__POINTY_NETWORK_ERRORS__.push(entry);
        if (window.__POINTY_NETWORK_ERRORS__.length > 10) window.__POINTY_NETWORK_ERRORS__.shift();
      }
      return res;
    }).catch(err => {
      const entry = `[Network] ${method} ${url} → FAILED (${err.message})`;
      window.__POINTY_NETWORK_ERRORS__.push(entry);
      if (window.__POINTY_NETWORK_ERRORS__.length > 10) window.__POINTY_NETWORK_ERRORS__.shift();
      throw err;
    });
  };

  // Determine current script API URL or default to hosted endpoint
  const scriptTag = document.currentScript;
  const project = (scriptTag && scriptTag.getAttribute('data-project')) || 'demo';
  const apiEndpoint = (scriptTag && scriptTag.getAttribute('data-api')) || 'https://devtools-studio.site/pointy/api/feedback';
  const apiBase = apiEndpoint.replace(/\/api\/feedback\/?$/, '');
  const hideBranding = (scriptTag && (scriptTag.getAttribute('data-hide-branding') === 'true' || scriptTag.getAttribute('data-whitelabel') === 'true'));
  const customLabel = (scriptTag && scriptTag.getAttribute('data-label'));
  
  // CSP Nonce Support: Read nonce from data-nonce attribute for CSP compliance
  const cspNonce = (scriptTag && scriptTag.getAttribute('data-nonce')) || null;

  // Load html2canvas asynchronously from self-hosted source (CSP-compliant)
  if (!window.html2canvas) {
    const h2c = document.createElement('script');
    h2c.src = `${apiBase}/static/html2canvas.min.js`;
    h2c.async = true;
    if (cspNonce) h2c.setAttribute('nonce', cspNonce);
    h2c.onerror = function() {
      console.error('[Pointy] Failed to load html2canvas from:', h2c.src);
    };
    document.head.appendChild(h2c);
  }

  let active = false;
  let hoveredEl = null;
  let audioRecorder = null;
  let audioChunks = [];
  let voiceNoteBase64 = null;

  function showPointyToast(message, isError = false) {
    let toast = document.getElementById('pointy-widget-toast');
    if (!toast) {
      toast = document.createElement('div');
      toast.id = 'pointy-widget-toast';
      document.body.appendChild(toast);
    }
    
    // Use CSS classes instead of inline styles
    toast.className = 'pointy-toast-visible' + (isError ? ' pointy-toast-error' : '');
    toast.innerHTML = (isError ? '⚠️ ' : (hideBranding ? '💬 ' : '🎯 ')) + message;
    
    clearTimeout(toast.__timer);
    toast.__timer = setTimeout(() => {
      toast.className = '';
    }, 3500);
  }

  // Create floating widget button
  const badge = document.createElement('button');
  badge.id = 'pointy-widget-btn';
  badge.innerHTML = customLabel ? customLabel : (hideBranding ? '💬 Leave Feedback' : '🎯 Pointy Feedback');
  document.body.appendChild(badge);
  badge.onclick = () => toggleInspector();

  // 2. Structural & Unique Selector Generator
  function generateCSSSelector(el) {
    if (!el || el === document.body) return 'body';
    const path = [];
    let curr = el;
    while (curr && curr !== document.body && curr !== document.documentElement) {
      let selector = curr.tagName.toLowerCase();
      if (curr.id) {
        selector += `#${curr.id}`;
        path.unshift(selector);
        break;
      } else {
        if (curr.className && typeof curr.className === 'string') {
          const classes = curr.className.split(' ').filter(c => c.trim() && !c.includes(':')).slice(0, 2).join('.');
          if (classes) selector += `.${classes}`;
        }
        let parent = curr.parentElement;
        if (parent) {
          let siblings = Array.from(parent.children).filter(c => c.tagName === curr.tagName);
          if (siblings.length > 1) {
            let index = siblings.indexOf(curr) + 1;
            selector += `:nth-of-type(${index})`;
          }
        }
      }
      path.unshift(selector);
      curr = curr.parentElement;
    }
    return path.join(' > ');
  }

  // 3. Computed CSS Specs Generator
  function getComputedSpecs(el) {
    if (!el) return "";
    const style = window.getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    return JSON.stringify({
      dimensions: `${Math.round(rect.width)}px × ${Math.round(rect.height)}px`,
      fontSize: style.fontSize,
      fontFamily: style.fontFamily.split(',')[0].replace(/"/g, ''),
      color: style.color,
      backgroundColor: style.backgroundColor,
      padding: style.padding,
      margin: style.margin,
      display: style.display
    });
  }


  // 4. Viewport & Device Specs
  function getViewportInfo() {
    return `${window.innerWidth}×${window.innerHeight} (Screen: ${screen.width}×${screen.height}, DPR: ${window.devicePixelRatio || 1}x, ${navigator.platform})`;
  }

  let hoverTooltipPill = null;
  function removeHoverPill() {
    if (hoverTooltipPill) {
      hoverTooltipPill.remove();
      hoverTooltipPill = null;
    }
  }

  function handleMouseOver(e) {
    if (!active) return;
    if (e.target.closest('#pointy-widget-btn') || e.target.closest('#pointy-modal-root') || e.target.closest('.pointy-live-pin') || e.target.closest('#pointy-hover-pill')) return;
    
    if (hoveredEl) {
      hoveredEl.classList.remove('pointy-inspector-hovered');
    }
    hoveredEl = e.target;
    hoveredEl.classList.add('pointy-inspector-hovered');

    // Position floating tag/dimension pill badge
    removeHoverPill();
    const rect = hoveredEl.getBoundingClientRect();
    const tag = hoveredEl.tagName.toLowerCase();
    const idStr = hoveredEl.id ? `#${hoveredEl.id}` : '';
    const clsStr = hoveredEl.className && typeof hoveredEl.className === 'string' ? `.${hoveredEl.className.trim().split(/\s+/)[0]}` : '';

    hoverTooltipPill = document.createElement('div');
    hoverTooltipPill.id = 'pointy-hover-pill';
    hoverTooltipPill.innerHTML = `&lt;${tag}${idStr}${clsStr}&gt; &nbsp;<span style="opacity:0.8;font-weight:400;">(${Math.round(rect.width)}×${Math.round(rect.height)}px)</span>`;
    hoverTooltipPill.style.top = `${Math.max(4, window.scrollY + rect.top - 28)}px`;
    hoverTooltipPill.style.left = `${Math.max(4, window.scrollX + rect.left)}px`;
    document.body.appendChild(hoverTooltipPill);
  }

  function handleMouseOut(e) {
    if (!active) return;
    if (hoveredEl) {
      hoveredEl.classList.remove('pointy-inspector-hovered');
      hoveredEl = null;
    }
    removeHoverPill();
  }

  // 2b. Capture element inner text + raw HTML tag for VS Code searchability
  function getElementText(el) {
    if (!el) return '';
    // Prefer the element's own direct text, not children
    const directText = Array.from(el.childNodes)
      .filter(n => n.nodeType === Node.TEXT_NODE)
      .map(n => n.textContent.trim())
      .filter(t => t.length > 0)
      .join(' ');
    if (directText.length > 0) return directText.slice(0, 120);
    // Fallback: innerText of element itself, trimmed
    return (el.innerText || el.textContent || '').trim().slice(0, 120);
  }

  function getElementTagSnippet(el) {
    if (!el) return '';
    // Capture the opening tag as a searchable string
    const tag = el.tagName.toLowerCase();
    const id = el.id ? ` id="${el.id}"` : '';
    const cls = el.className && typeof el.className === 'string' ? ` class="${el.className.trim().split(/\s+/).slice(0,3).join(' ')}"` : '';
    return `<${tag}${id}${cls}>`;
  }

  async function handleClick(e) {
    if (!active) return;
    if (e.target.closest('#pointy-widget-btn') || e.target.closest('#pointy-modal-root') || e.target.closest('.pointy-live-pin')) return;

    e.preventDefault();
    e.stopPropagation();

    const target = e.target;
    const selector = generateCSSSelector(target);
    const computedCSS = getComputedSpecs(target);
    const viewportInfo = getViewportInfo();
    const elementText = getElementText(target);
    const elementTagHtml = getElementTagSnippet(target);
    
    // Log target DOM element selection into session trace
    window.__POINTY_CONSOLE_LOGS__.push(`[Log] Selected DOM target: <${target.tagName.toLowerCase()}> '${(elementText || selector).slice(0, 40)}'`);

    if (hoveredEl) {
      hoveredEl.classList.remove('pointy-inspector-hovered');
      hoveredEl = null;
    }

    // Open Modal IMMEDIATELY with 0ms latency
    openFeedbackModal(selector, computedCSS, viewportInfo, target, elementText, elementTagHtml);
    toggleInspector(false);
  }

  // 5. Voice Note Recorder Handler
  async function toggleAudioRecord(btn) {
    if (audioRecorder && audioRecorder.state === "recording") {
      audioRecorder.stop();
      btn.innerText = "⏳ Processing Audio...";
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      audioRecorder = new MediaRecorder(stream);
      audioRecorder.ondataavailable = e => audioChunks.push(e.data);
      audioRecorder.onstop = () => {
        const blob = new Blob(audioChunks, { type: 'audio/webm' });
        const reader = new FileReader();
        reader.readAsDataURL(blob);
        reader.onloadend = () => {
          voiceNoteBase64 = reader.result;
          btn.innerText = "✅ Voice Note Attached!";
          btn.style.background = "#10b981";
        };
        stream.getTracks().forEach(track => track.stop());
      };
      audioRecorder.start();
      btn.innerText = "🔴 Recording (Click to Stop)...";
      btn.style.background = "#ef4444";
    } catch (err) {
      showPointyToast("Microphone access denied or not supported.", true);
    }
  }

  function getVisualTargetRect(el) {
    if (!el) return { left: 0, top: 0, width: 0, height: 0 };
    const rawRect = el.getBoundingClientRect();
    try {
      if (el.childNodes.length > 0 && typeof document.createRange === 'function') {
        const range = document.createRange();
        range.selectNodeContents(el);
        const contentRect = range.getBoundingClientRect();
        if (contentRect.width > 10 && contentRect.width < rawRect.width - 20) {
          return contentRect;
        }
      }
    } catch (e) {}
    return rawRect;
  }

  let attachmentBase64 = null;
  let attachmentName = null;

  function initCanvasAnnotation(canvas, baseImgSrc) {
    const ctx = canvas.getContext('2d');
    const img = new Image();
    let shapes = [];
    let isDrawing = false;
    let startX = 0;
    let startY = 0;
    let currentTool = 'arrow';
    let currentColor = '#ef4444';

    img.crossOrigin = 'anonymous';
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      redraw();
    };
    img.src = baseImgSrc;

    function redraw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);

      shapes.forEach(s => drawShape(s));
    }

    function drawShape(s) {
      ctx.save();
      const color = s.color || currentColor;
      if (s.tool === 'arrow') {
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = Math.max(4, Math.round(canvas.width / 150));
        
        // Line
        ctx.beginPath();
        ctx.moveTo(s.x1, s.y1);
        ctx.lineTo(s.x2, s.y2);
        ctx.stroke();

        // Arrowhead
        const angle = Math.atan2(s.y2 - s.y1, s.x2 - s.x1);
        const headLen = Math.max(16, Math.round(canvas.width / 40));
        ctx.beginPath();
        ctx.moveTo(s.x2, s.y2);
        ctx.lineTo(s.x2 - headLen * Math.cos(angle - Math.PI / 6), s.y2 - headLen * Math.sin(angle - Math.PI / 6));
        ctx.lineTo(s.x2 - headLen * Math.cos(angle + Math.PI / 6), s.y2 - headLen * Math.sin(angle + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
      } else if (s.tool === 'box') {
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(4, Math.round(canvas.width / 150));
        ctx.fillStyle = color + '26';
        const w = s.x2 - s.x1;
        const h = s.y2 - s.y1;
        ctx.fillRect(s.x1, s.y1, w, h);
        ctx.strokeRect(s.x1, s.y1, w, h);
      } else if (s.tool === 'text') {
        const fontSize = Math.max(18, Math.round(canvas.width / 45));
        ctx.font = `700 ${fontSize}px system-ui, sans-serif`;
        const textMetrics = ctx.measureText(s.text || '');
        const pad = 6;
        
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(s.x1 - pad, s.y1 - fontSize, textMetrics.width + (pad * 2), fontSize + (pad * 2));
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(s.x1 - pad, s.y1 - fontSize, textMetrics.width + (pad * 2), fontSize + (pad * 2));

        ctx.fillStyle = color;
        ctx.fillText(s.text || '', s.x1, s.y1);
      } else if (s.tool === 'blur') {
        const x = Math.min(s.x1, s.x2);
        const y = Math.min(s.y1, s.y2);
        const w = Math.abs(s.x2 - s.x1);
        const h = Math.abs(s.y2 - s.y1);
        if (w > 2 && h > 2) {
          // Pixelate blur effect
          const tempCanvas = document.createElement('canvas');
          const tempCtx = tempCanvas.getContext('2d');
          tempCanvas.width = Math.max(1, Math.floor(w / 12));
          tempCanvas.height = Math.max(1, Math.floor(h / 12));
          tempCtx.drawImage(canvas, x, y, w, h, 0, 0, tempCanvas.width, tempCanvas.height);
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(tempCanvas, 0, 0, tempCanvas.width, tempCanvas.height, x, y, w, h);
        }
      }
      ctx.restore();
    }

    function getCanvasCoords(e) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      return {
        x: (e.clientX - rect.left) * scaleX,
        y: (e.clientY - rect.top) * scaleY
      };
    }

    canvas.onmousedown = (e) => {
      const coords = getCanvasCoords(e);
      startX = coords.x;
      startY = coords.y;

      if (currentTool === 'text') {
        const userText = prompt('Type text annotation to place on screenshot:');
        if (userText && userText.trim()) {
          shapes.push({ tool: 'text', x1: startX, y1: startY, text: userText.trim(), color: currentColor });
          redraw();
        }
        return;
      }
      isDrawing = true;
    };

    canvas.onmousemove = (e) => {
      if (!isDrawing) return;
      const coords = getCanvasCoords(e);
      redraw();
      drawShape({ tool: currentTool, x1: startX, y1: startY, x2: coords.x, y2: coords.y, color: currentColor });
    };

    canvas.onmouseup = (e) => {
      if (!isDrawing) return;
      isDrawing = false;
      const coords = getCanvasCoords(e);
      shapes.push({ tool: currentTool, x1: startX, y1: startY, x2: coords.x, y2: coords.y, color: currentColor });
      redraw();
    };

    return {
      setTool: (t) => { currentTool = t; },
      setColor: (c) => { currentColor = c; },
      undo: () => { shapes.pop(); redraw(); },
      reset: () => { shapes = []; redraw(); },
      toDataURL: () => canvas.toDataURL('image/jpeg', 0.88)
    };
  }

  function openFeedbackModal(selector, computedCSS, viewportInfo, targetEl, elementText, elementTagHtml) {
    voiceNoteBase64 = null;
    attachmentBase64 = null;
    attachmentName = null;
    let screenshotBase64 = null;
    let canvasController = null;

    const savedSender = localStorage.getItem('pointy_reporter_name') || 'Client / Reviewer';

    // Auto-detect smart defaults from available diagnostic signals
    const consoleLogs = window.__POINTY_CONSOLE_LOGS__ || [];
    const networkLogs = window.__POINTY_NETWORK_ERRORS__ || [];
    let defaultBugType = 'ui_bug';
    let defaultPriority = 'p2_medium';
    if (networkLogs.length > 0) {
      defaultBugType = 'broken_feature';
      defaultPriority = 'p1_high';
    }
    if (consoleLogs.some(l => l.includes('[Uncaught]') || l.includes('[Error]'))) {
      defaultBugType = 'crash_error';
      defaultPriority = 'p0_critical';
    }

    let root = document.getElementById('pointy-modal-root');
    if (!root) {
      root = document.createElement('div');
      root.id = 'pointy-modal-root';
      document.body.appendChild(root);
    }

    root.innerHTML = `
      <div style="position:fixed;top:0;left:0;right:0;bottom:0;z-index:9999999;background:rgba(15,23,42,0.85);backdrop-filter:blur(10px);display:flex;align-items:center;justify-content:center;padding:16px;font-family:system-ui,-apple-system,sans-serif;">
        <div style="background:#1e293b;border:1px solid rgba(56,189,248,0.3);border-radius:18px;width:96vw;max-width:1240px;height:92vh;max-height:860px;box-shadow:0 25px 60px -15px rgba(0,0,0,0.8);color:#f8fafc;display:flex;flex-direction:column;overflow:hidden;">
          
          <!-- TOP STUDIO HEADER BAR -->
          <div style="display:flex;align-items:center;justify-content:space-between;padding:14px 22px;background:#0f172a;border-bottom:1px solid #334155;flex-shrink:0;">
            <div style="display:flex;align-items:center;gap:12px;overflow:hidden;">
              <h3 style="margin:0;font-size:1.15rem;color:#38bdf8;font-weight:800;white-space:nowrap;">🎯 Visual Feedback Studio</h3>
              <span style="font-size:0.75rem;color:#94a3b8;background:#1e293b;padding:3px 10px;border-radius:12px;font-weight:600;">${window.location.pathname}</span>
              <code style="font-size:0.72rem;background:#1e293b;padding:2px 8px;border-radius:6px;color:#cbd5e1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:320px;">${selector}</code>
            </div>
            <button id="pointy-header-close-btn" style="background:transparent;border:none;color:#94a3b8;font-size:1.2rem;font-weight:700;cursor:pointer;padding:4px 8px;">✕</button>
          </div>

          <!-- MAIN 2-COLUMN STUDIO WORKSPACE -->
          <div style="display:flex;flex:1;overflow:hidden;flex-direction:row;" id="pointy-studio-body">
            
            <!-- LEFT COLUMN: HUGE HIGH-RES CANVAS WORKSPACE (68% width) -->
            <div style="flex:1;display:flex;flex-direction:column;background:#020617;padding:16px;overflow:hidden;border-right:1px solid #334155;">
              <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;flex-shrink:0;flex-wrap:wrap;gap:8px;">
                <div style="font-size:0.82rem;font-weight:700;color:#94a3b8;display:flex;align-items:center;gap:6px;">
                  🎨 Canvas Studio Tools <span style="font-size:0.7rem;font-weight:400;color:#64748b;">(Click & drag on screenshot to annotate)</span>
                </div>
                <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
                  <button id="tool-arrow" type="button" style="background:#2563eb;color:white;border:none;padding:5px 10px;border-radius:6px;font-size:0.75rem;font-weight:700;cursor:pointer;">🏹 Arrow</button>
                  <button id="tool-box" type="button" style="background:#374151;color:white;border:none;padding:5px 10px;border-radius:6px;font-size:0.75rem;font-weight:700;cursor:pointer;">🔲 Box</button>
                  <button id="tool-text" type="button" style="background:#374151;color:white;border:none;padding:5px 10px;border-radius:6px;font-size:0.75rem;font-weight:700;cursor:pointer;">🔤 Text</button>
                  <button id="tool-blur" type="button" style="background:#374151;color:white;border:none;padding:5px 10px;border-radius:6px;font-size:0.75rem;font-weight:700;cursor:pointer;">🌫️ Blur</button>
                  
                  <!-- COLOR PALETTE SWATCHES -->
                  <div style="display:flex;gap:4px;align-items:center;background:#0f172a;padding:3px 8px;border-radius:6px;border:1px solid #334155;">
                    <span id="color-red" style="width:14px;height:14px;border-radius:50%;background:#ef4444;cursor:pointer;display:inline-block;border:2px solid white;" title="Red"></span>
                    <span id="color-blue" style="width:14px;height:14px;border-radius:50%;background:#38bdf8;cursor:pointer;display:inline-block;border:2px solid transparent;" title="Blue"></span>
                    <span id="color-green" style="width:14px;height:14px;border-radius:50%;background:#34d399;cursor:pointer;display:inline-block;border:2px solid transparent;" title="Green"></span>
                    <span id="color-yellow" style="width:14px;height:14px;border-radius:50%;background:#fbbf24;cursor:pointer;display:inline-block;border:2px solid transparent;" title="Yellow"></span>
                  </div>

                  <button id="tool-undo" type="button" style="background:#475569;color:white;border:none;padding:5px 9px;border-radius:6px;font-size:0.75rem;font-weight:600;cursor:pointer;" title="Undo step">↩️ Undo</button>
                  <button id="tool-reset" type="button" style="background:#475569;color:white;border:none;padding:5px 9px;border-radius:6px;font-size:0.75rem;font-weight:600;cursor:pointer;" title="Reset all">🗑️ Clear</button>
                </div>
              </div>

              <!-- CANVAS CONTAINER TAKES FULL HEIGHT -->
              <div id="pointy-canvas-container" style="flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#090d16;border-radius:12px;border:1px solid #1e293b;position:relative;">
                <canvas id="pointy-annotation-canvas" style="max-width:100%;max-height:100%;object-fit:contain;cursor:crosshair;box-shadow:0 10px 30px rgba(0,0,0,0.7);"></canvas>
              </div>
            </div>

            <!-- RIGHT COLUMN: FORM METADATA & SUBMISSION SIDEBAR (360px) -->
            <div style="width:360px;flex-shrink:0;background:#1e293b;padding:20px;display:flex;flex-direction:column;justify-content:space-between;overflow-y:auto;">
              <div>
                <label style="display:block;font-size:0.78rem;font-weight:600;color:#cbd5e1;margin-bottom:6px;">Your Name / Role:</label>
                <input id="pointy-sender-input" type="text" value="${savedSender}" placeholder="e.g. Sarah (Marketing)" style="width:100%;box-sizing:border-box;padding:10px 14px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:white;font-size:0.88rem;margin-bottom:14px;">

                <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px;">
                  <div>
                    <label style="display:block;font-size:0.75rem;font-weight:600;color:#94a3b8;margin-bottom:4px;">🚦 Priority:</label>
                    <select id="pointy-priority-input" style="width:100%;padding:8px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:white;font-size:0.82rem;font-weight:700;cursor:pointer;">
                      ${[['p0_critical','🚨 P0 — Critical'],['p1_high','🔴 P1 — High'],['p2_medium','🟡 P2 — Medium'],['p3_low','🟢 P3 — Low']].map(([v,l])=>`<option value="${v}" ${v===defaultPriority?'selected':''}>${l}</option>`).join('')}
                    </select>
                  </div>
                  <div>
                    <label style="display:block;font-size:0.75rem;font-weight:600;color:#94a3b8;margin-bottom:4px;">🏷️ Bug Type:</label>
                    <select id="pointy-bugtype-input" style="width:100%;padding:8px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:white;font-size:0.82rem;cursor:pointer;">
                      ${[['ui_bug','🎨 UI / Visual Bug'],['broken_feature','💥 Broken Feature'],['typo_content','✏️ Typo / Content'],['crash_error','🚨 Crash / Error'],['performance','⚡ Performance'],['other','💬 Other']].map(([v,l])=>`<option value="${v}" ${v===defaultBugType?'selected':''}>${l}</option>`).join('')}
                    </select>
                  </div>
                </div>

                <label style="display:block;font-size:0.78rem;font-weight:600;color:#cbd5e1;margin-bottom:6px;">Feedback / Change Request:</label>
                <textarea id="pointy-comment-input" rows="5" placeholder="Describe the issue or design tweak in detail..." style="width:100%;box-sizing:border-box;padding:10px 14px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:white;font-size:0.88rem;margin-bottom:14px;resize:none;line-height:1.4;"></textarea>

                <!-- MEDIA ATTACHMENTS -->
                <div style="display:flex;flex-direction:column;gap:8px;margin-bottom:16px;">
                  <button id="pointy-voice-btn" type="button" style="background:#0f172a;border:1px solid #334155;color:#f3f4f6;padding:9px 14px;border-radius:8px;font-size:0.8rem;font-weight:600;cursor:pointer;display:flex;align-items:center;gap:6px;justify-content:center;">🔒 Voice Notes (Agency $149)</button>
                  
                  <input type="file" id="pointy-file-input" style="display:none;" accept="image/*,.pdf,.doc,.docx,.txt,.png,.jpg">
                  <button id="pointy-attach-btn" type="button" style="background:#0f172a;border:1px solid #334155;color:#f3f4f6;padding:9px 14px;border-radius:8px;font-size:0.8rem;font-weight:600;cursor:pointer;display:flex;align-items:center;gap:6px;justify-content:center;">📎 Attach File / Document</button>

                  <span id="pointy-file-badge" style="display:none;font-size:0.78rem;color:#38bdf8;font-weight:700;background:#0f172a;padding:6px 12px;border-radius:8px;border:1px solid #0284c7;text-align:center;"></span>
                </div>
              </div>

              <div>
                <div id="pointy-modal-error-container" style="margin-bottom:12px;"></div>
                <div style="display:flex;gap:10px;">
                  <button id="pointy-cancel-btn" type="button" style="flex:1;background:transparent;border:1px solid #334155;color:#94a3b8;padding:11px;border-radius:8px;cursor:pointer;font-size:0.85rem;font-weight:600;">Cancel</button>
                  <button id="pointy-send-btn" type="button" style="flex:2;background:linear-gradient(135deg,#2563eb,#0284c7);border:none;color:white;padding:11px;border-radius:8px;cursor:pointer;font-weight:700;font-size:0.9rem;box-shadow:0 4px 14px rgba(37,99,235,0.4);">Send Ticket &rarr;</button>
                </div>
              </div>
            </div>

          </div>
        </div>
      </div>
    `;

    // Container screenshot rendering with html2canvas
    if (window.html2canvas && targetEl) {
      let p1 = targetEl.parentElement;
      let p2 = p1 && p1.parentElement;
      let captureTarget = targetEl;
      if (p2 && p2 !== document.body && p2 !== document.documentElement && p2.offsetHeight < 1200) {
        captureTarget = p2;
      } else if (p1 && p1 !== document.body && p1 !== document.documentElement && p1.offsetHeight < 1200) {
        captureTarget = p1;
      }

      const tempAttr = 'data-pointy-target-' + Date.now();
      targetEl.setAttribute(tempAttr, 'true');

      window.html2canvas(captureTarget, {
        logging: false,
        useCORS: true,
        scale: 2,
        onclone: (clonedDoc) => {
          const clonedEl = clonedDoc.querySelector('[' + tempAttr + ']');
          if (clonedEl) {
            clonedEl.style.cssText += '; outline: 6px solid #ef4444 !important; outline-offset: 3px !important; border: 4px solid #ef4444 !important; background: rgba(239, 68, 68, 0.20) !important; box-shadow: 0 0 0 4px rgba(239, 68, 68, 0.40) !important;';
          }
        },
        ignoreElements: (el) => el.id === 'pointy-modal-root' || el.id === 'pointy-widget-btn' || el.id === 'pointy-widget-toast'
      }).then(canvas => {
        targetEl.removeAttribute(tempAttr);
        screenshotBase64 = canvas.toDataURL('image/jpeg', 0.90);
        
        const container = document.getElementById('pointy-canvas-container');
        const annCanvas = document.getElementById('pointy-annotation-canvas');
        if (container && annCanvas) {
          container.style.display = 'block';
          canvasController = initCanvasAnnotation(annCanvas, screenshotBase64);

          // Setup toolbar buttons
          const setBtnState = (activeId) => {
            ['tool-arrow','tool-box','tool-text','tool-blur'].forEach(id => {
              const b = document.getElementById(id);
              if (b) b.style.background = (id === activeId) ? '#2563eb' : '#374151';
            });
          };

          const setColorState = (activeId) => {
            ['color-red','color-blue','color-green','color-yellow'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.style.borderColor = (id === activeId) ? 'white' : 'transparent';
            });
          };

          document.getElementById('tool-arrow').onclick = () => { canvasController.setTool('arrow'); setBtnState('tool-arrow'); };
          document.getElementById('tool-box').onclick = () => { canvasController.setTool('box'); setBtnState('tool-box'); };
          const textBtn = document.getElementById('tool-text');
          if (textBtn) textBtn.onclick = () => { canvasController.setTool('text'); setBtnState('tool-text'); };
          document.getElementById('tool-blur').onclick = () => { canvasController.setTool('blur'); setBtnState('tool-blur'); };
          
          const cred = document.getElementById('color-red');
          if (cred) cred.onclick = () => { canvasController.setColor('#ef4444'); setColorState('color-red'); };
          const cblue = document.getElementById('color-blue');
          if (cblue) cblue.onclick = () => { canvasController.setColor('#38bdf8'); setColorState('color-blue'); };
          const cgreen = document.getElementById('color-green');
          if (cgreen) cgreen.onclick = () => { canvasController.setColor('#34d399'); setColorState('color-green'); };
          const cyellow = document.getElementById('color-yellow');
          if (cyellow) cyellow.onclick = () => { canvasController.setColor('#fbbf24'); setColorState('color-yellow'); };

          const undoBtn = document.getElementById('tool-undo');
          if (undoBtn) undoBtn.onclick = () => { canvasController.undo(); };
          document.getElementById('tool-reset').onclick = () => { canvasController.reset(); };
        }
      }).catch(() => {
        targetEl.removeAttribute(tempAttr);
      });
    }

    // Attach File button trigger
    const fileInput = document.getElementById('pointy-file-input');
    const attachBtn = document.getElementById('pointy-attach-btn');
    const fileBadge = document.getElementById('pointy-file-badge');

    attachBtn.onclick = () => fileInput.click();
    fileInput.onchange = (e) => {
      const file = e.target.files[0];
      if (!file) return;
      if (file.size > 5 * 1024 * 1024) {
        showPointyToast("File size exceeds 5MB limit!", true);
        return;
      }
      const reader = new FileReader();
      reader.readAsDataURL(file);
      reader.onloadend = () => {
        attachmentBase64 = reader.result;
        attachmentName = file.name;
        fileBadge.style.display = 'inline-block';
        fileBadge.textContent = `📎 ${file.name.slice(0, 18)}`;
        attachBtn.textContent = '✅ Attached!';
        attachBtn.style.background = '#059669';
      };
    };

  document.getElementById('pointy-voice-btn').onclick = function() {
    showPointyToast("🔒 Voice Note recording requires Agency Unlimited Pass ($149 Lifetime)!", true);
  };
    document.getElementById('pointy-cancel-btn').onclick = () => root.remove();
    const headerClose = document.getElementById('pointy-header-close-btn');
    if (headerClose) headerClose.onclick = () => root.remove();
    document.getElementById('pointy-send-btn').onclick = async function() {
      const sendBtn = this;
      const comment = document.getElementById('pointy-comment-input').value.trim();
      const sender = document.getElementById('pointy-sender-input').value.trim();
      const priority = document.getElementById('pointy-priority-input').value;
      const bugType = document.getElementById('pointy-bugtype-input').value;
      
      if (!comment && !voiceNoteBase64 && !attachmentBase64) {
        showPointyToast("Please enter a comment, record audio, or attach a file!", true);
        return;
      }

      // Save sender name in localStorage for smart profile memory
      if (sender) {
        try { localStorage.setItem('pointy_reporter_name', sender); } catch(e){}
      }

      // Export annotated screenshot from canvas controller
      if (canvasController) {
        try { screenshotBase64 = canvasController.toDataURL(); } catch(e){}
      }

      sendBtn.disabled = true;
      sendBtn.innerHTML = "⏳ Submitting Ticket...";
      sendBtn.style.opacity = "0.7";
      sendBtn.style.cursor = "wait";

      try {
        const res = await fetch(apiEndpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_id: project,
            comment: comment || (attachmentName ? `📎 Attached File: ${attachmentName}` : "🎤 Voice Note Feedback"),
            sender: sender || "Client / Reviewer",
            priority: priority,
            bug_type: bugType,
            element_selector: selector,
            element_text: elementText || '',
            element_tag_html: elementTagHtml || '',
            screenshot_base64: screenshotBase64,
            browser_info: `${navigator.platform} (${window.innerWidth}x${window.innerHeight})`,
            page_url: window.location.href,
            page_path: window.location.pathname || '/',
            console_logs: (window.__POINTY_CONSOLE_LOGS__ || []).join("\n"),
            network_errors: (window.__POINTY_NETWORK_ERRORS__ || []).join("\n"),
            voice_note_base64: voiceNoteBase64,
            attachment_base64: attachmentBase64,
            attachment_name: attachmentName,
            computed_css: computedCSS,
            viewport_info: viewportInfo
          })
        });
        const data = await res.json();
        if (res.ok) {
          showPointyToast(`Feedback Ticket #${data.pin_number || ''} recorded!`);
          fetchLivePins();
          root.remove();
        } else {
          let errContainer = document.getElementById("pointy-modal-error-container");
          if (errContainer) {
            errContainer.innerHTML = `
              <div style="background:#fee2e2;border:1px solid #ef4444;color:#991b1b;padding:10px 12px;border-radius:8px;font-size:0.75rem;font-weight:700;line-height:1.4;display:flex;align-items:center;justify-content:space-between;gap:8px;">
                <div style="flex:1;">🚨 ${data.detail || "Limit reached for this project!"}</div>
              </div>
            `;
          }
          sendBtn.disabled = false;
          sendBtn.innerHTML = "Send Ticket &rarr;";
          sendBtn.style.opacity = "1";
          sendBtn.style.cursor = "pointer";
        }
      } catch (err) {
        showPointyToast("Error sending feedback ticket: " + err.message, true);
        sendBtn.disabled = false;
      }
    };
  }

  // 6. Live Staging Pins Fetching & Interactive Rendering
  async function fetchLivePins() {
    try {
      const res = await fetch(`${apiBase}/api/feedback?project_id=${project}`);
      const data = await res.json();
      if (data.status === "success" && data.feedback) {
        renderLivePins(data.feedback);
      }
    } catch (e) {}
  }

  function renderLivePins(tickets) {
    document.querySelectorAll('.pointy-live-pin').forEach(p => p.remove());
    const currentPath = window.location.pathname || '/';

    tickets.forEach(ticket => {
      if (!ticket.element_selector) return;
      // Route-aware pin filtering: only render pin if page_path matches current URL route (or is universal '/')
      if (ticket.page_path && ticket.page_path !== '/' && ticket.page_path !== currentPath) return;

      try {
        const target = document.querySelector(ticket.element_selector);
        if (!target) return;

        const rect = target.getBoundingClientRect();
        const pin = document.createElement('div');
        pin.className = 'pointy-live-pin';
        const isResolved = ticket.status === 'resolved';
        const hasReply = !!ticket.dev_reply;

        let pinLabel = `🎯 #${ticket.pin_number || ticket.id}`;
        if (isResolved) pinLabel += ' ✓';
        if (hasReply) pinLabel += ' 💬 Reply';

        pin.innerHTML = pinLabel;
        pin.className = 'pointy-live-pin' + (isResolved ? ' pointy-pin-resolved' : '') + (hasReply ? ' pointy-pin-with-reply' : '');
        pin.style.top = `${window.scrollY + rect.top - 14}px`;
        pin.style.left = `${window.scrollX + rect.left + 8}px`;
        
        let pinTooltip = null;
        pin.onmouseenter = () => {
          if (pinTooltip) pinTooltip.remove();
          pinTooltip = document.createElement('div');
          pinTooltip.className = 'pointy-pin-tooltip';
          pinTooltip.style.top = `${window.scrollY + rect.top - 54}px`;
          pinTooltip.style.left = `${window.scrollX + rect.left + 8}px`;
          pinTooltip.innerHTML = `
            <div style="font-weight:800;color:#38bdf8;margin-bottom:2px;display:flex;align-items:center;justify-content:space-between;">
              <span>🎯 Ticket #${ticket.pin_number || ticket.id}</span>
              ${hasReply ? '<span style="font-size:9px;background:#0284c7;color:white;padding:1px 5px;border-radius:4px;">💬 Reply</span>' : ''}
            </div>
            <div style="color:#e2e8f0;font-size:11px;line-height:1.3;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">"${ticket.comment}"</div>
            <div style="font-size:10px;color:#94a3b8;margin-top:4px;">By: ${ticket.sender || 'Client'}</div>
          `;
          document.body.appendChild(pinTooltip);
        };
        pin.onmouseleave = () => {
          if (pinTooltip) { pinTooltip.remove(); pinTooltip = null; }
        };

        pin.onclick = (e) => {
          e.stopPropagation();
          if (pinTooltip) { pinTooltip.remove(); pinTooltip = null; }
          openTicketDetailsModal(ticket);
        };
        document.body.appendChild(pin);
      } catch (err) {}
    });
  }

  function openTicketDetailsModal(ticket) {
    let root = document.getElementById('pointy-modal-root');
    if (!root) {
      root = document.createElement('div');
      root.id = 'pointy-modal-root';
      document.body.appendChild(root);
    }

    const isResolved = ticket.status === 'resolved';
    const hasReply = !!ticket.dev_reply;

    root.innerHTML = `
      <div style="position:fixed;top:0;left:0;right:0;bottom:0;z-index:9999999;background:rgba(15,23,42,0.78);backdrop-filter:blur(8px);display:flex;align-items:center;justify-content:center;font-family:system-ui,-apple-system,sans-serif;">
        <div style="background:#1e293b;border:1px solid rgba(37,99,235,0.3);border-radius:16px;padding:24px;width:400px;box-shadow:0 20px 25px -5px rgba(0,0,0,0.5);color:#f8fafc;">
          
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <h3 style="margin:0;font-size:1.15rem;color:${isResolved ? '#34d399' : '#38bdf8'};font-weight:800;">🎯 Ticket #${ticket.pin_number || ticket.id}</h3>
            <span style="font-size:0.72rem;font-weight:700;padding:3px 10px;border-radius:12px;background:${isResolved ? '#065f46' : '#1e3a8a'};color:white;">${ticket.status.toUpperCase()}</span>
          </div>

          <div style="font-size:0.75rem;color:#94a3b8;margin-bottom:10px;">Submitted by: <strong style="color:#f8fafc;">${ticket.sender}</strong></div>

          <div style="background:#0f172a;padding:12px 14px;border-radius:8px;font-size:0.9rem;color:#e2e8f0;margin-bottom:14px;line-height:1.4;border-left:3px solid #38bdf8;">
            "${ticket.comment}"
          </div>

          ${ticket.voice_note_base64 ? `
            <div style="margin-bottom:14px;background:#0f172a;padding:10px;border-radius:8px;">
              <div style="font-size:0.72rem;color:#94a3b8;margin-bottom:4px;">🎤 Voice Note Recording:</div>
              <audio controls src="${ticket.voice_note_base64}" style="width:100%;height:36px;"></audio>
            </div>
          ` : ''}

          <!-- CLIENT-DEVELOPER CHAT THREAD SECTION -->
          <div style="background:#0f172a;border:1px solid #334155;padding:12px;border-radius:10px;margin-bottom:14px;">
            <div style="font-weight:800;font-size:0.75rem;margin-bottom:6px;color:#38bdf8;display:flex;align-items:center;gap:4px;">
              💬 CLIENT & DEVELOPER LIVE CHAT THREAD:
            </div>
            ${hasReply ? `
              <div style="background:#1e293b;border-left:3px solid #38bdf8;padding:8px 10px;border-radius:6px;font-size:0.82rem;color:#e2e8f0;margin-bottom:10px;line-height:1.4;white-space:pre-wrap;">${ticket.dev_reply}</div>
            ` : '<div style="font-size:0.75rem;color:#64748b;margin-bottom:10px;font-style:italic;">No developer reply yet. Start the conversation below!</div>'}

            <div style="display:flex;gap:6px;">
              <input id="pointy-client-chat-input" type="text" placeholder="Type a follow-up reply to developer..." style="flex:1;padding:7px 10px;background:#1e293b;border:1px solid #334155;border-radius:6px;color:white;font-size:0.8rem;">
              <button id="pointy-client-chat-send" style="background:#2563eb;color:white;border:none;padding:7px 12px;border-radius:6px;font-size:0.78rem;font-weight:700;cursor:pointer;">Send</button>
            </div>
          </div>

          <div style="display:flex;gap:8px;justify-content:flex-end;">
            <button id="pointy-close-btn" style="background:transparent;border:1px solid #334155;color:#94a3b8;padding:8px 16px;border-radius:6px;cursor:pointer;font-size:0.8rem;font-weight:600;">Close</button>
          </div>
        </div>
      </div>
    `;

    document.getElementById('pointy-close-btn').onclick = () => root.remove();

    const chatSendBtn = document.getElementById('pointy-client-chat-send');
    if (chatSendBtn) {
      chatSendBtn.onclick = async () => {
        const input = document.getElementById('pointy-client-chat-input');
        const text = input ? input.value.trim() : '';
        if (!text) return;

        chatSendBtn.disabled = true;
        chatSendBtn.textContent = '...';

        const senderName = localStorage.getItem('pointy_reporter_name') || 'Client';
        const newReplyHistory = ticket.dev_reply
          ? `${ticket.dev_reply}\n💬 ${senderName}: ${text}`
          : `💬 ${senderName}: ${text}`;

        try {
          const res = await fetch(`${apiBase}/api/feedback/${ticket.id}/reply`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reply_text: newReplyHistory, project_key: project })
          });
          if (res.ok) {
            showPointyToast("Reply sent to developer!");
            ticket.dev_reply = newReplyHistory;
            openTicketDetailsModal(ticket);
            fetchLivePins();
          } else {
            showPointyToast("Failed to send reply", true);
            chatSendBtn.disabled = false;
            chatSendBtn.textContent = 'Send';
          }
        } catch (err) {
          showPointyToast("Error sending reply", true);
          chatSendBtn.disabled = false;
          chatSendBtn.textContent = 'Send';
        }
      };
    }
  }

  function toggleInspector(flag) {
    active = flag !== undefined ? flag : !active;
    if (active) {
      badge.textContent = '🔴 Click Any Element';
      document.body.style.cursor = 'crosshair';
      document.addEventListener('mouseover', handleMouseOver);
      document.addEventListener('mouseout', handleMouseOut);
      document.addEventListener('click', handleClick, true);
    } else {
      badge.textContent = '🎯 Pointy Feedback';
      document.body.style.cursor = 'default';
      document.removeEventListener('mouseover', handleMouseOver);
      document.removeEventListener('mouseout', handleMouseOut);
      document.removeEventListener('click', handleClick, true);
      if (hoveredEl) {
        hoveredEl.classList.remove('pointy-inspector-hovered');
        hoveredEl = null;
      }
    }
  }

  // Load live pins on init
  if (document.readyState === 'complete') fetchLivePins();
  else window.addEventListener('load', fetchLivePins);

})();
