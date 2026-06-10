# 🤟 LibrasAI v2.0 — Tradutor de Sinais para Voz

Reconhecimento de Libras em tempo real com síntese de voz.
Pipeline: **Câmera → MediaPipe → LSTM → Text-to-Speech**

---

## Estrutura do projeto

```
libras-ai-v2/
│
├── index.html                 ← Ponto de entrada (abrir no browser)
│
├── src/
│   ├── css/
│   │   └── style.css          ← Todos os estilos
│   └── js/
│       ├── app.js             ← Orquestrador (conecta tudo)
│       ├── camera.js          ← Câmera + MediaPipe
│       ├── classifier.js      ← Modelo LSTM + inferência
│       ├── tts.js             ← Síntese de voz (Web Speech API)
│       └── ui.js              ← Manipulação do DOM
│
├── python/
│   ├── collect_data.py        ← Etapa 1: coleta de landmarks
│   ├── train_model.py         ← Etapa 2: treina o LSTM
│   └── export_to_tfjs.py      ← Etapa 3: exporta para o browser
│
├── data/
│   └── landmarks_dataset.csv  ← gerado por collect_data.py
│
├── model/
│   ├── saved_model/           ← gerado por train_model.py
│   │   ├── libras_lstm.keras
│   │   ├── labels.json
│   │   └── norm_params.npz
│   └── tfjs_model/            ← gerado por export_to_tfjs.py
│       ├── model.json         ← carregado pelo browser
│       ├── labels.json
│       ├── norm_params.json
│       └── group1-shard*.bin
│
└── .vscode/
    ├── extensions.json        ← sugere Live Server
    └── settings.json          ← porta 5500
```

---

## Como rodar (modo demo — sem treinar)

1. Abra esta pasta no VS Code
2. Instale a extensão **Live Server** (sugerida automaticamente)
3. Clique com botão direito em `index.html` → **Open with Live Server**
4. Clique **Iniciar Câmera** → permita o acesso
5. Use os botões do vocabulário para demonstração

---

## Como treinar o modelo (vocabulário: Olá · Sim · Não)

### 1. Instalar dependências

```bash
pip install mediapipe opencv-python numpy pandas tensorflow scikit-learn matplotlib seaborn tensorflowjs
```

### 2. Coletar dados

```bash
cd python
python collect_data.py
```

- Pressione `1` → Olá · `2` → Sim · `3` → Não
- Pressione `SPACE` fazendo o gesto por ~1 segundo
- Colete **150 amostras por sinal** para boa acurácia
- Pressione `Q` para salvar

### 3. Treinar

```bash
python train_model.py
```

Gera o modelo em `model/saved_model/`. Abre gráfico com acurácia.

### 4. Exportar para o browser

```bash
python export_to_tfjs.py
```

Gera `model/tfjs_model/` com os arquivos que o browser carrega.

### 5. Rodar

Abra o `index.html` com Live Server. O badge no topo muda para **LSTM real ✓**.

---

## Vocabulário (3 sinais)

| Sinal | Gesto em Libras |
|-------|-----------------|
| Olá   | Mão aberta com aceno |
| Sim   | Punho com movimento afirmativo |
| Não   | Indicador ou mão negando |

---

## Atalhos de teclado

| Tecla   | Ação |
|---------|------|
| `Space` | Demo: reconhece sinal aleatório |
| `Esc`   | Para a câmera |

---

## Tecnologias

| Camada | Tecnologia |
|--------|------------|
| Câmera | WebRTC getUserMedia |
| Landmarks | MediaPipe Hands (Google) |
| Modelo | TensorFlow.js / Keras LSTM |
| Voz | Web Speech API (pt-BR) |
| Interface | HTML5 + CSS3 + JS vanilla |
