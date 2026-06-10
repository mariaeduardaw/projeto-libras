/**
 * src/js/app.js
 * Orquestrador principal — LibrasAI v2.0
 *
 * Conecta Camera → Classifier → TTS → UI.
 * Não contém lógica de câmera, modelo ou DOM diretamente.
 */

(() => {

  // ── Estado da aplicação ───────────────────────────────────────────
  const state = {
    running:       false,
    mode:          'auto',      // 'auto' | 'demo'
    phraseTokens:  [],
    lastSign:      null,
    lastSignTime:  0,
    DEBOUNCE_MS:   2200,        // intervalo mínimo entre reconhecimentos
  };

  // ── Inicialização ─────────────────────────────────────────────────
  async function init() {
    _bindControls();
    _bindVocabChips();
    _bindPhrase();
    _bindKeyboard();
    UI.setPipeline(0);
    UI.setStatus('off', 'Câmera desligada');
    console.info('[App] LibrasAI v2.0 pronto.');
  }

  // ── Iniciar câmera ────────────────────────────────────────────────
  async function startCamera() {
    UI.setLoading('Carregando modelo...');
    UI.setStatus('loading', 'Iniciando...');

    // 1. Tenta carregar modelo LSTM real
    const modelReady = await Classifier.load();
    UI.setModelBadge(modelReady);
    UI.setPipeline(1);

    // 2. Inicia câmera
    try {
      UI.setLoading('Abrindo câmera...');
      await Camera.start();
    } catch (err) {
      _handleCameraError(err);
      return;
    }

    state.running = true;
    UI.setCameraActive(true);
    UI.setStatus('active', 'MediaPipe ativo');
    UI.setPipeline(2);

    // 3. Registra callbacks da câmera
    Camera.onHandsResult(_onHandsResult);
    Camera.onFpsUpdate(({ fps, latency }) => {
      UI.setPerf({ fps, latency });
    });
  }

  // ── Parar câmera ──────────────────────────────────────────────────
  function stopCamera() {
    Camera.stop();
    Classifier.reset();
    state.running   = false;
    state.lastSign  = null;
    UI.setCameraActive(false);
    UI.setStatus('off', 'Câmera desligada');
    UI.setPipeline(0);
    UI.setConfidence(0);
    UI.setPerf({ fps: '--', latency: '--', numHands: 0 });
    TTS.cancel();
  }

  // ── Callback principal de resultado da câmera ─────────────────────
  function _onHandsResult({ landmarks, numHands }) {
    UI.setPerf({ numHands });

    if (!landmarks || state.mode === 'demo') {
      UI.setConfidence(0);
      return;
    }

    // Etapa 2: MediaPipe processou
    UI.setPipeline(2);

    // Etapa 3: Classificação LSTM
    UI.setPipeline(3);
    const result = Classifier.process(landmarks);

    if (!result) {
      UI.setConfidence(0);
      return;
    }

    UI.setConfidence(result.confidence);

    // Debounce: evita repetir o mesmo sinal muito rapidamente
    const now = Date.now();
    const isNew = result.sign !== state.lastSign ||
                  now - state.lastSignTime > state.DEBOUNCE_MS;

    if (isNew) {
      state.lastSign     = result.sign;
      state.lastSignTime = now;
      _onSignDetected(result.sign, result.confidence);
    }
  }

  // ── Sinal detectado ───────────────────────────────────────────────
  function _onSignDetected(sign, confidence) {
    // Etapa 4: Texto
    UI.setPipeline(4);
    UI.showResult(sign, confidence);
    UI.flashChip(sign);
    UI.addHistory(sign, confidence);
    _addToPhrase(sign);

    // Etapa 5: TTS
    const { rate, volume, autoSpeak } = UI.getTTSSettings();
    if (autoSpeak) {
      setTimeout(() => {
        UI.setPipeline(5);
        UI.setSpeaking(true);
        TTS.speak(sign, {
          rate,
          volume,
          onEnd: () => UI.setSpeaking(false),
        });
      }, 250);
    }
  }

  // ── Construtor de frases ──────────────────────────────────────────
  function _addToPhrase(sign) {
    state.phraseTokens.push(sign);
    UI.renderPhrase(state.phraseTokens);
  }

  function _speakPhrase() {
    if (!state.phraseTokens.length) return;
    const { rate, volume } = UI.getTTSSettings();
    const text = state.phraseTokens.join(' ');
    UI.setSpeaking(true);
    TTS.speak(text, { rate, volume, onEnd: () => UI.setSpeaking(false) });
  }

  function _clearPhrase() {
    state.phraseTokens = [];
    UI.renderPhrase([]);
    TTS.cancel();
  }

  // ── Bindings de controles ─────────────────────────────────────────
  function _bindControls() {
    UI.el.btnStart.addEventListener('click', startCamera);
    UI.el.btnStop.addEventListener('click',  stopCamera);

    UI.el.modeTabs.forEach(tab => {
      tab.addEventListener('click', () => {
        state.mode = tab.dataset.mode;
        UI.el.modeTabs.forEach(t => t.classList.remove('mode-tab--active'));
        tab.classList.add('mode-tab--active');
      });
    });
  }

  function _bindVocabChips() {
    UI.el.vocabChips.forEach(chip => {
      chip.addEventListener('click', () => {
        const sign = chip.dataset.sign;
        // Anima pipeline para demo
        [1,2,3,4].forEach((step, i) =>
          setTimeout(() => UI.setPipeline(step), i * 120));
        setTimeout(() => {
          const conf = 0.82 + Math.random() * 0.16;
          _onSignDetected(sign, conf);
          UI.setConfidence(conf);
        }, 480);
      });
    });
  }

  function _bindPhrase() {
    UI.el.btnSpeakPhrase.addEventListener('click', _speakPhrase);
    UI.el.btnClearPhrase.addEventListener('click', _clearPhrase);

    // Clique em token remove da frase
    UI.el.phraseBox.addEventListener('click', e => {
      const token = e.target.closest('.phrase-token');
      if (!token) return;
      const idx = parseInt(token.dataset.idx, 10);
      state.phraseTokens.splice(idx, 1);
      UI.renderPhrase(state.phraseTokens);
    });
  }

  function _bindKeyboard() {
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape')   stopCamera();
      if (e.key === ' ' && !e.repeat) {
        e.preventDefault();
        if (state.running) {
          const signs = ['Olá', 'Sim', 'Não'];
          const sign  = signs[Math.floor(Math.random() * signs.length)];
          _onSignDetected(sign, 0.75 + Math.random() * 0.22);
        }
      }
    });
  }

  // ── Erro de câmera ────────────────────────────────────────────────
  function _handleCameraError(err) {
    console.error('[App] Erro de câmera:', err);
    UI.setCameraActive(false);

    const isPermission = err.name === 'NotAllowedError';
    const isNotFound   = err.name === 'NotFoundError';

    if (isPermission || isNotFound) {
      UI.setStatus('off', isPermission ? 'Permissão negada' : 'Câmera não encontrada');
      alert(
        isPermission
          ? 'Permissão de câmera negada.\nAtive nas configurações do browser e recarregue.'
          : 'Nenhuma câmera encontrada.\nUse os botões do vocabulário para demonstração.'
      );
    } else {
      UI.setStatus('off', 'Erro ao abrir câmera');
    }
    // Restaura botão
    UI.el.btnStart.disabled  = false;
    UI.el.btnStart.innerHTML = '▶ Iniciar Câmera';
    UI.el.btnStart.style.cssText = '';
  }

  // ── Inicia quando o DOM estiver pronto ────────────────────────────
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
