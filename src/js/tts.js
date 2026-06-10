/**
 * src/js/tts.js
 * Módulo de Síntese de Voz (Text-to-Speech)
 *
 * Responsabilidade única: converter texto em fala pt-BR.
 * Usa a Web Speech API nativa do browser.
 * Em produção: substitua speak() por chamada à Azure Neural TTS.
 */

const TTS = (() => {

  // Garante que as vozes pt-BR sejam carregadas
  let _voices = [];
  if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => {
      _voices = window.speechSynthesis.getVoices();
    };
  }

  function _getBestVoice() {
    if (!_voices.length) _voices = window.speechSynthesis.getVoices();
    return (
      _voices.find(v => v.lang === 'pt-BR') ||
      _voices.find(v => v.lang.startsWith('pt')) ||
      null
    );
  }

  /**
   * Fala o texto informado.
   * @param {string} text   - Texto a ser falado
   * @param {object} opts   - { rate, volume, onStart, onEnd }
   */
  function speak(text, opts = {}) {
    if (!('speechSynthesis' in window)) {
      console.warn('[TTS] Web Speech API não disponível neste browser.');
      return;
    }

    const {
      rate    = 1.0,
      volume  = 1.0,
      onStart = () => {},
      onEnd   = () => {},
    } = opts;

    window.speechSynthesis.cancel();

    const utter      = new SpeechSynthesisUtterance(text);
    utter.lang       = 'pt-BR';
    utter.rate       = rate;
    utter.volume     = volume;
    utter.voice      = _getBestVoice();
    utter.onstart    = onStart;
    utter.onend      = onEnd;
    utter.onerror    = (e) => console.error('[TTS] Erro:', e.error);

    window.speechSynthesis.speak(utter);
  }

  function cancel() {
    window.speechSynthesis.cancel();
  }

  return { speak, cancel };

})();
