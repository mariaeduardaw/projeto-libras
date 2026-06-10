/**
 * src/js/camera.js
 * Módulo de Câmera e Rastreamento MediaPipe
 *
 * Responsabilidades:
 *   - Acessar a câmera via getUserMedia
 *   - Inicializar o MediaPipe Hands
 *   - Renderizar landmarks no canvas
 *   - Emitir evento "handResult" com os landmarks detectados
 */

const Camera = (() => {

  // ── Elementos ─────────────────────────────────────────────────────
  const _video  = document.getElementById('js-video');
  const _canvas = document.getElementById('js-canvas');
  const _ctx    = _canvas.getContext('2d');

  // ── Estado ────────────────────────────────────────────────────────
  let _stream    = null;
  let _hands     = null;
  let _running   = false;
  let _animFrame = null;

  // Callbacks registrados por app.js
  let _onHandsResult  = () => {};
  let _onFpsUpdate    = () => {};

  // FPS counter
  let _fpsFrames = 0;
  let _fpsLast   = Date.now();

  // ── Inicialização do MediaPipe ────────────────────────────────────
  function _initMediaPipe() {
    if (typeof Hands === 'undefined') {
      console.warn('[Camera] MediaPipe Hands não carregado — modo fallback.');
      return false;
    }

    _hands = new Hands({
      locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`,
    });

    _hands.setOptions({
      maxNumHands:             1,
      modelComplexity:         1,
      minDetectionConfidence:  0.65,
      minTrackingConfidence:   0.55,
    });

    _hands.onResults(_onMediaPipeResults);
    return true;
  }

  // ── Handler de resultados MediaPipe ──────────────────────────────
  function _onMediaPipeResults(results) {
    if (!_running) return;

    _ctx.save();
    _ctx.clearRect(0, 0, _canvas.width, _canvas.height);
    _ctx.drawImage(results.image, 0, 0, _canvas.width, _canvas.height);

    const numHands = results.multiHandLandmarks?.length ?? 0;

    if (numHands > 0) {
      const landmarks = results.multiHandLandmarks[0];

      // Desenha ossos e pontos
      if (typeof drawConnectors !== 'undefined') {
        drawConnectors(_ctx, landmarks, HAND_CONNECTIONS,
          { color: 'rgba(124,111,247,0.55)', lineWidth: 2 });
        drawLandmarks(_ctx, landmarks,
          { color: '#7c6ff7', fillColor: '#4ade80', radius: 3.5 });
      } else {
        _drawFallback(landmarks);
      }

      // Emite evento com landmarks normalizados
      _onHandsResult({ landmarks, numHands });
    } else {
      _onHandsResult({ landmarks: null, numHands: 0 });
    }

    _ctx.restore();
  }

  // ── Desenho manual (sem drawing_utils) ───────────────────────────
  function _drawFallback(landmarks) {
    const W = _canvas.width, H = _canvas.height;
    const connections = [
      [0,1],[1,2],[2,3],[3,4],
      [0,5],[5,6],[6,7],[7,8],
      [0,9],[9,10],[10,11],[11,12],
      [0,13],[13,14],[14,15],[15,16],
      [0,17],[17,18],[18,19],[19,20],
      [5,9],[9,13],[13,17],
    ];
    _ctx.strokeStyle = 'rgba(124,111,247,0.6)';
    _ctx.lineWidth   = 2;
    connections.forEach(([a, b]) => {
      _ctx.beginPath();
      _ctx.moveTo(landmarks[a].x * W, landmarks[a].y * H);
      _ctx.lineTo(landmarks[b].x * W, landmarks[b].y * H);
      _ctx.stroke();
    });
    landmarks.forEach(lm => {
      _ctx.beginPath();
      _ctx.arc(lm.x * W, lm.y * H, 3.5, 0, Math.PI * 2);
      _ctx.fillStyle = '#4ade80';
      _ctx.fill();
    });
  }

  // ── Loop de renderização ──────────────────────────────────────────
  function _loop() {
    if (!_running) return;

    const t0 = performance.now();

    // FPS
    _fpsFrames++;
    const now = Date.now();
    if (now - _fpsLast >= 1000) {
      _onFpsUpdate({ fps: _fpsFrames, latency: Math.round(performance.now() - t0) });
      _fpsFrames = 0;
      _fpsLast   = now;
    }

    // Envia frame ao MediaPipe (assíncrono)
    if (_video.readyState >= 2) {
      _canvas.width  = _video.videoWidth  || _canvas.width;
      _canvas.height = _video.videoHeight || _canvas.height;

      if (_hands) {
        _hands.send({ image: _video }).catch(() => {});
      } else {
        // Sem MediaPipe: só renderiza o vídeo
        _ctx.drawImage(_video, 0, 0);
        _onHandsResult({ landmarks: null, numHands: 0 });
      }
    }

    _animFrame = requestAnimationFrame(_loop);
  }

  // ── API pública ───────────────────────────────────────────────────

  async function start() {
    _stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
    });
    _video.srcObject = _stream;
    await _video.play();

    _canvas.width  = _video.videoWidth  || 1280;
    _canvas.height = _video.videoHeight || 720;

    _running = true;
    _initMediaPipe();
    _loop();
  }

  function stop() {
    _running = false;
    if (_animFrame)   cancelAnimationFrame(_animFrame);
    if (_stream)      _stream.getTracks().forEach(t => t.stop());
    if (_hands)       _hands.close();
    _stream = _hands = _animFrame = null;
    _ctx.clearRect(0, 0, _canvas.width, _canvas.height);
  }

  function onHandsResult(cb) { _onHandsResult = cb; }
  function onFpsUpdate(cb)   { _onFpsUpdate   = cb; }

  return { start, stop, onHandsResult, onFpsUpdate };

})();
