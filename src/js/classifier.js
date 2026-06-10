/**
 * src/js/classifier.js
 * Módulo de Classificação de Sinais (LSTM)
 *
 * Responsabilidade: carregar o modelo TF.js, manter o buffer de
 * sequência temporal e realizar a inferência frame a frame.
 *
 * Se o modelo não existir (model/tfjs_model/model.json),
 * cai automaticamente no classificador heurístico de fallback.
 */

const Classifier = (() => {

  // ── Constantes ────────────────────────────────────────────────────
  const SEQ_LENGTH    = 30;    // frames por janela temporal
  const NUM_FEATURES  = 63;    // 21 landmarks × (x, y, z)
  const CONFIDENCE_THRESHOLD = 0.60;

  // Vocabulário com exatamente 3 sinais (deve bater com labels.json)
  const VOCAB = ['Olá', 'Sim', 'Não'];

  // ── Estado interno ────────────────────────────────────────────────
  let _model    = null;
  let _labels   = null;
  let _normMean = null;
  let _normStd  = null;
  let _buffer   = [];          // janela deslizante de frames
  let _usingReal = false;

  // ── Carregamento ─────────────────────────────────────────────────
  async function load() {
    const BASE = 'model/tfjs_model';
    try {
      _model  = await tf.loadLayersModel(`${BASE}/model.json`);
      _labels = await fetch(`${BASE}/labels.json`).then(r => r.json());

      const norm  = await fetch(`${BASE}/norm_params.json`).then(r => r.json());
      _normMean   = tf.tensor(norm.mean);  // shape [1,1,63]
      _normStd    = tf.tensor(norm.std);

      _usingReal  = true;
      console.info('[Classifier] Modelo LSTM real carregado.', _labels);
    } catch (e) {
      _usingReal = false;
      console.warn('[Classifier] Modelo não encontrado — usando heurísticas.', e.message);
    }
    return _usingReal;
  }

  // ── Feature extraction ────────────────────────────────────────────
  /**
   * Converte array de landmarks MediaPipe em vetor de 63 floats,
   * normalizado pelo pulso (landmark 0) para ser invariante à posição.
   */
  function _extractFeatures(landmarks) {
    const wrist = landmarks[0];
    const flat  = [];
    for (const lm of landmarks) {
      flat.push(lm.x - wrist.x, lm.y - wrist.y, lm.z);
    }
    return flat;  // [63]
  }

  // ── Inferência com modelo real ────────────────────────────────────
  function _inferReal() {
    return tf.tidy(() => {
      let t = tf.tensor3d([_buffer]);            // [1, 30, 63]
      if (_normMean && _normStd) {
        t = t.sub(_normMean).div(_normStd);      // normalização z-score
      }
      const probs   = Array.from(_model.predict(t).dataSync());
      const maxIdx  = probs.indexOf(Math.max(...probs));
      const conf    = probs[maxIdx];
      if (conf < CONFIDENCE_THRESHOLD) return null;
      return { sign: _labels[String(maxIdx)], confidence: conf };
    });
  }

  // ── Heurísticas de fallback (sem modelo treinado) ─────────────────
  function _inferHeuristic(landmarks) {
    const tips  = [4, 8, 12, 16, 20];
    const bases = [3, 7, 11, 15, 19];
    let ext = 0;
    tips.forEach((t, i) => {
      if (landmarks[t].y < landmarks[bases[i]].y - 0.04) ext++;
    });
    const conf = 0.52 + Math.random() * 0.18;
    if (ext >= 4) return { sign: 'Olá',  confidence: conf };
    if (ext <= 1) return { sign: 'Não',  confidence: conf };
    return       { sign: 'Sim',  confidence: conf };
  }

  // ── API pública ───────────────────────────────────────────────────
  /**
   * Processa um frame de landmarks e retorna classificação quando
   * o buffer de 30 frames estiver completo.
   *
   * @param {Array} landmarks  - Array de 21 objetos {x, y, z}
   * @returns {{ sign: string, confidence: number } | null}
   */
  function process(landmarks) {
    const flat = _extractFeatures(landmarks);
    _buffer.push(flat);
    if (_buffer.length > SEQ_LENGTH) _buffer.shift();
    if (_buffer.length < SEQ_LENGTH) return null;

    return _usingReal
      ? _inferReal()
      : _inferHeuristic(landmarks);
  }

  function reset() { _buffer = []; }

  function isReal() { return _usingReal; }

  return { load, process, reset, isReal, VOCAB };

})();
