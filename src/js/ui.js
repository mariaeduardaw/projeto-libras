/**
 * src/js/ui.js
 * Módulo de Interface (UI)
 *
 * Responsabilidade única: manipular o DOM.
 * Nenhuma lógica de negócio aqui — apenas setters e listeners.
 */

const UI = (() => {

  // ── Elementos cacheados ───────────────────────────────────────────
  const el = {
    statusDot:    document.getElementById('js-status-dot'),
    statusLabel:  document.getElementById('js-status-label'),
    modelBadge:   document.getElementById('js-model-badge'),

    btnStart:     document.getElementById('js-btn-start'),
    btnStop:      document.getElementById('js-btn-stop'),
    modeTabs:     document.querySelectorAll('.mode-tab'),
    vocabChips:   document.querySelectorAll('.vocab-chip'),

    camOverlay:   document.getElementById('js-cam-overlay'),
    handGuide:    document.getElementById('js-hand-guide'),
    perf:         document.getElementById('js-perf'),
    fps:          document.getElementById('js-fps'),
    lat:          document.getElementById('js-lat'),
    hands:        document.getElementById('js-hands'),

    confBar:      document.getElementById('js-conf-bar'),
    confFill:     document.getElementById('js-conf-fill'),
    confPct:      document.getElementById('js-conf-pct'),

    pipeSteps:    [1,2,3,4,5].map(i => document.getElementById(`js-ps-${i}`)),

    resultBox:    document.getElementById('js-result-box'),
    resultEmpty:  document.getElementById('js-result-empty'),
    resultWord:   document.getElementById('js-result-word'),
    resultConf:   document.getElementById('js-result-conf'),
    speakingWave: document.getElementById('js-speaking'),

    rateSlider:   document.getElementById('js-rate'),
    rateVal:      document.getElementById('js-rate-val'),
    volSlider:    document.getElementById('js-vol'),
    volVal:       document.getElementById('js-vol-val'),
    autoSpeak:    document.getElementById('js-auto-speak'),

    phraseBox:    document.getElementById('js-phrase-box'),
    btnSpeakPhrase: document.getElementById('js-btn-speak-phrase'),
    btnClearPhrase: document.getElementById('js-btn-clear-phrase'),

    historyList:  document.getElementById('js-history-list'),
  };

  // ── Status ────────────────────────────────────────────────────────
  function setStatus(state, text) {
    el.statusDot.className   = 'status-dot';
    el.statusLabel.textContent = text;
    if (state === 'active')  el.statusDot.classList.add('status-dot--active');
    if (state === 'loading') el.statusDot.classList.add('status-dot--loading');
  }

  function setModelBadge(ready) {
    el.modelBadge.textContent = ready
      ? 'LSTM real ✓'
      : 'Heurísticas (sem modelo)';
    el.modelBadge.classList.toggle('header__model-badge--ready', ready);
  }

  // ── Câmera on/off ─────────────────────────────────────────────────
  function setCameraActive(active) {
    el.camOverlay.classList.toggle('camera-overlay--hidden', active);
    el.handGuide.classList.toggle('hand-guide--visible', active);
    el.perf.hidden    = !active;
    el.confBar.hidden = !active;

    el.btnStart.disabled = active;
    el.btnStop.disabled  = !active;

    if (active) {
      el.btnStart.innerHTML = '🔴 Ao vivo';
      el.btnStart.style.cssText = 'background:#0f2a0f;color:#4ade80;';
    } else {
      el.btnStart.innerHTML = '▶ Iniciar Câmera';
      el.btnStart.style.cssText = '';
    }
  }

  function setLoading(text) {
    el.btnStart.disabled  = true;
    el.btnStart.innerHTML = `⏳ ${text}`;
  }

  // ── Pipeline ──────────────────────────────────────────────────────
  function setPipeline(activeStep) {
    el.pipeSteps.forEach((step, i) => {
      step.className = 'pipeline__step';
      if (i < activeStep - 1) step.classList.add('pipeline__step--done');
      else if (i === activeStep - 1) step.classList.add('pipeline__step--active');
    });
  }

  // ── Métricas ──────────────────────────────────────────────────────
  function setPerf({ fps, latency, numHands }) {
    if (fps      !== undefined) el.fps.textContent   = fps;
    if (latency  !== undefined) el.lat.textContent   = latency;
    if (numHands !== undefined) el.hands.textContent = numHands;
  }

  function setConfidence(ratio) {
    const pct = Math.round(ratio * 100);
    el.confFill.style.width  = `${pct}%`;
    el.confPct.textContent   = `${pct}%`;
  }

  // ── Resultado ─────────────────────────────────────────────────────
  function showResult(sign, confidence) {
    el.resultEmpty.hidden = true;
    el.resultBox.classList.add('result-box--has-result');

    // Re-anima o elemento (força reflow)
    el.resultWord.hidden = true;
    void el.resultWord.offsetWidth;
    el.resultWord.textContent = sign;
    el.resultWord.hidden      = false;

    el.resultConf.textContent = `${Math.round(confidence * 100)}% confiança`;
    el.resultConf.hidden      = false;
  }

  function setSpeaking(active) {
    el.speakingWave.hidden = !active;
  }

  // ── Vocab chips ───────────────────────────────────────────────────
  function flashChip(sign) {
    el.vocabChips.forEach(chip => {
      chip.classList.remove('vocab-chip--flash', 'vocab-chip--recognized');
      if (chip.dataset.sign === sign) {
        chip.classList.add('vocab-chip--flash');
        setTimeout(() => {
          chip.classList.remove('vocab-chip--flash');
          chip.classList.add('vocab-chip--recognized');
        }, 700);
      }
    });
  }

  // ── Frase ─────────────────────────────────────────────────────────
  function renderPhrase(tokens) {
    if (tokens.length === 0) {
      el.phraseBox.innerHTML =
        '<span class="phrase-box__empty">Sinais reconhecidos aparecem aqui...</span>';
      return;
    }
    el.phraseBox.innerHTML = tokens
      .map((t, i) => `<span class="phrase-token" data-idx="${i}">${t}</span>`)
      .join('');
  }

  // ── Histórico ─────────────────────────────────────────────────────
  function addHistory(sign, confidence) {
    // Remove placeholder inicial
    const placeholder = el.historyList.querySelector('.history-list__empty');
    if (placeholder) placeholder.remove();

    const time = new Date().toLocaleTimeString('pt-BR',
      { hour: '2-digit', minute: '2-digit', second: '2-digit' });

    const li = document.createElement('li');
    li.className = 'history-item';
    li.innerHTML = `
      <span class="history-item__word">${sign}</span>
      <span class="history-item__meta">
        <span class="history-item__conf">${Math.round(confidence * 100)}%</span>
        <span>${time}</span>
      </span>`;

    el.historyList.insertBefore(li, el.historyList.firstChild);

    // Limita a 30 itens
    while (el.historyList.children.length > 30) {
      el.historyList.removeChild(el.historyList.lastChild);
    }
  }

  // ── Sliders ───────────────────────────────────────────────────────
  function getTTSSettings() {
    return {
      rate:      parseFloat(el.rateSlider.value),
      volume:    parseFloat(el.volSlider.value),
      autoSpeak: el.autoSpeak.checked,
    };
  }

  // Atualiza labels dos sliders
  el.rateSlider.addEventListener('input', () => {
    el.rateVal.textContent = parseFloat(el.rateSlider.value).toFixed(1);
  });
  el.volSlider.addEventListener('input', () => {
    el.volVal.textContent  = parseFloat(el.volSlider.value).toFixed(1);
  });

  return {
    el,
    setStatus,
    setModelBadge,
    setCameraActive,
    setLoading,
    setPipeline,
    setPerf,
    setConfidence,
    showResult,
    setSpeaking,
    flashChip,
    renderPhrase,
    addHistory,
    getTTSSettings,
  };

})();
