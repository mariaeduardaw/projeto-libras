"""
python/export_to_tfjs.py
══════════════════════════════════════════════════════════
ETAPA 3 — Exportação do modelo Keras para TensorFlow.js.

Converte o modelo treinado para um formato que o browser
pode carregar diretamente, sem servidor ou back-end.

Uso:
    python export_to_tfjs.py

Saída (em model/tfjs_model/):
    model.json          → carregado por tf.loadLayersModel()
    group1-shard*.bin   → pesos do modelo
    labels.json         → { "0": "Nao", "1": "Ola", "2": "Sim" }
    norm_params.json    → { "mean": [...], "std": [...] }

Requisitos:
    pip install tensorflowjs tensorflow
══════════════════════════════════════════════════════════
"""

import os, sys, json, shutil

try:
    import tensorflowjs as tfjs
    import tensorflow   as tf
    import numpy        as np
except ImportError:
    print("❌ Dependências faltando. Instale com:")
    print("   pip install tensorflowjs tensorflow numpy")
    sys.exit(1)

SRC_MODEL  = '../model/saved_model/libras_lstm.keras'
SRC_LABELS = '../model/saved_model/labels.json'
SRC_NORM   = '../model/saved_model/norm_params.npz'
OUT_DIR    = '../model/tfjs_model'

# ── Verificar arquivos ─────────────────────────────────────────────
print("🔍 Verificando arquivos...")
missing = [p for p in [SRC_MODEL, SRC_LABELS, SRC_NORM]
           if not os.path.exists(p)]
if missing:
    for m in missing:
        print(f"  ❌ Não encontrado: {m}")
    print("\n  Execute primeiro: python train_model.py")
    sys.exit(1)

print("  ✓ Todos os arquivos encontrados.")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Exportar modelo ────────────────────────────────────────────────
print("\n🔄 Carregando modelo Keras...")
model = tf.keras.models.load_model(SRC_MODEL)
model.summary()

print(f"\n🔄 Convertendo para TensorFlow.js → {OUT_DIR}/")
tfjs.converters.save_keras_model(model, OUT_DIR)
print("  ✓ model.json + weights exportados")

# ── Copiar labels.json ─────────────────────────────────────────────
shutil.copy(SRC_LABELS, f'{OUT_DIR}/labels.json')
print("  ✓ labels.json copiado")

# ── Converter norm_params.npz → norm_params.json ──────────────────
norm = np.load(SRC_NORM)
norm_json = {
    'mean': norm['mean'].tolist(),
    'std':  norm['std'].tolist(),
}
with open(f'{OUT_DIR}/norm_params.json', 'w') as f:
    json.dump(norm_json, f)
print("  ✓ norm_params.json exportado")

# ── Resultado ─────────────────────────────────────────────────────
print(f"\n✅ Exportação concluída em {OUT_DIR}/\n")
print("  Arquivos gerados:")
total_kb = 0
for fname in sorted(os.listdir(OUT_DIR)):
    size = os.path.getsize(f'{OUT_DIR}/{fname}')
    unit = 'MB' if size > 1_000_000 else 'KB'
    val  = size // 1_048_576 if size > 1_000_000 else size // 1024
    total_kb += size // 1024
    print(f"    {fname:44s} {val} {unit}")
print(f"\n  Tamanho total: ~{total_kb} KB")

print("""
─────────────────────────────────────────────────────────
  Pronto! Abra o index.html com Live Server.

  O app detecta automaticamente os arquivos em:
    model/tfjs_model/model.json

  Ao clicar "Iniciar Câmera", o badge no topo
  muda para "LSTM real ✓" confirmando o carregamento.
─────────────────────────────────────────────────────────
""")
