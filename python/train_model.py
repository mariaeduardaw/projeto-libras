"""
python/train_model.py
══════════════════════════════════════════════════════════
ETAPA 2 — Treinamento do modelo LSTM.

Lê o dataset gerado por collect_data.py e treina uma rede
LSTM para classificar 3 sinais: Olá | Sim | Não

Uso:
    python train_model.py

Saída (em model/saved_model/):
    libras_lstm.keras     → modelo treinado
    labels.json           → { "0": "Nao", "1": "Ola", "2": "Sim" }
    norm_params.npz       → mean/std para normalização no browser

Imagens geradas na pasta python/:
    training_results.png  → acurácia + loss + matriz de confusão

Requisitos:
    pip install tensorflow scikit-learn matplotlib seaborn numpy pandas
══════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json, os, sys

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import (confusion_matrix,
                                     classification_report)
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models    import Sequential
from tensorflow.keras.layers    import (LSTM, Dense, Dropout,
                                         BatchNormalization, Input)
from tensorflow.keras.callbacks import (EarlyStopping,
                                         ReduceLROnPlateau,
                                         ModelCheckpoint)
from tensorflow.keras.utils     import to_categorical

# ── Configuração ───────────────────────────────────────────────────
DATA_CSV    = '../data/landmarks_dataset.csv'
OUTPUT_DIR  = '../model/saved_model'
SEQ_LENGTH  = 30
N_FEATURES  = 63      # 21 landmarks × (x, y, z)
EPOCHS      = 300
BATCH       = 32
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🤟 Treinamento LSTM — LibrasAI (3 sinais: Olá / Sim / Não)")
print("─" * 56)

# ── 1. Carregar dataset ────────────────────────────────────────────
print("\n[1/5] Carregando dataset...")
if not os.path.exists(DATA_CSV):
    print(f"  ❌ {DATA_CSV} não encontrado.")
    print("  Execute primeiro: python collect_data.py")
    sys.exit(1)

df         = pd.read_csv(DATA_CSV)
feat_cols  = [c for c in df.columns if c != 'label']
X_flat     = df[feat_cols].values.astype(np.float32)
y_raw      = df['label'].values
X          = X_flat.reshape(-1, SEQ_LENGTH, N_FEATURES)

classes, counts = np.unique(y_raw, return_counts=True)
print(f"  Total de amostras: {len(X)}")
for c, n in zip(classes, counts):
    ok = "✓" if n >= 100 else "⚠ poucos dados (mín. 100)"
    print(f"    {c:6s}  {n:4d} amostras  {ok}")

if len(classes) != 3:
    print(f"\n  ⚠ Esperado 3 classes (Ola, Sim, Nao), encontrado {len(classes)}.")
    print("  Verifique o dataset e colete amostras faltantes.")

# ── 2. Encoding + divisão ─────────────────────────────────────────
print("\n[2/5] Preparando dados...")

le      = LabelEncoder()
y_enc   = le.fit_transform(y_raw)
y_cat   = to_categorical(y_enc)
n_cls   = len(le.classes_)

# 70 / 15 / 15
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X, y_cat, test_size=0.30, random_state=42, stratify=y_cat)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, random_state=42)

print(f"  Treino: {len(X_tr)}  |  Val: {len(X_val)}  |  Teste: {len(X_te)}")

# Normalização Z-score
mean_ = X_tr.mean(axis=(0, 1), keepdims=True)
std_  = X_tr.std(axis=(0, 1),  keepdims=True) + 1e-8
X_tr  = (X_tr  - mean_) / std_
X_val = (X_val - mean_) / std_
X_te  = (X_te  - mean_) / std_

np.savez(f'{OUTPUT_DIR}/norm_params.npz', mean=mean_, std=std_)

# ── 3. Arquitetura LSTM ───────────────────────────────────────────
print("\n[3/5] Construindo modelo LSTM...")

model = Sequential([
    Input(shape=(SEQ_LENGTH, N_FEATURES)),

    LSTM(64, return_sequences=True),
    BatchNormalization(),
    Dropout(0.2),

    LSTM(128),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.3),

    Dense(n_cls, activation='softmax'),
], name='LibrasLSTM_3sinais')

model.compile(
    optimizer=tf.keras.optimizers.Adam(lr=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)
model.summary()

# ── 4. Treinar ────────────────────────────────────────────────────
print("\n[4/5] Treinando...")

callbacks = [
    EarlyStopping(
        monitor='val_accuracy', patience=30,
        restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=15, min_lr=1e-6, verbose=1),
    ModelCheckpoint(
        f'{OUTPUT_DIR}/libras_lstm.keras',
        save_best_only=True, monitor='val_accuracy', verbose=0),
]

hist = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH,
    callbacks=callbacks,
    verbose=1,
)

# ── 5. Avaliar + Salvar ───────────────────────────────────────────
print("\n[5/5] Avaliando...")

loss, acc = model.evaluate(X_te, y_te, verbose=0)
print(f"\n  ✅ Acurácia no teste: {acc * 100:.2f}%")
print(f"     Loss:              {loss:.4f}")

y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
y_true = np.argmax(y_te, axis=1)
print("\n" + classification_report(y_true, y_pred, target_names=le.classes_))

# Salvar labels.json
labels = {str(i): str(name) for i, name in enumerate(le.classes_)}
with open(f'{OUTPUT_DIR}/labels.json', 'w', encoding='utf-8') as f:
    json.dump(labels, f, ensure_ascii=False, indent=2)
print(f"  Labels: {labels}")

# ── Gráficos ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f'LibrasAI — Acurácia final: {acc*100:.1f}%',
             fontsize=13, fontweight='bold')

ax = axes[0]
ax.plot(hist.history['accuracy'],     label='Treino', color='#7c6ff7', lw=2)
ax.plot(hist.history['val_accuracy'], label='Val',    color='#4ade80', lw=2)
ax.axhline(acc, color='#fbbf24', ls='--', lw=1.5, label=f'Teste {acc:.2%}')
ax.set_title('Acurácia'); ax.legend(); ax.grid(alpha=0.3); ax.set_ylim([0, 1])

ax = axes[1]
ax.plot(hist.history['loss'],     label='Treino', color='#f87171', lw=2)
ax.plot(hist.history['val_loss'], label='Val',    color='#fb923c', lw=2)
ax.set_title('Loss'); ax.legend(); ax.grid(alpha=0.3)

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[2],
            xticklabels=le.classes_, yticklabels=le.classes_)
axes[2].set_title('Matriz de Confusão')
axes[2].set_xlabel('Predito'); axes[2].set_ylabel('Real')

plt.tight_layout()
plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n📊 training_results.png salvo")

print(f"\n📁 Arquivos em {OUTPUT_DIR}/:")
for fname in sorted(os.listdir(OUTPUT_DIR)):
    kb = os.path.getsize(f'{OUTPUT_DIR}/{fname}') // 1024
    print(f"    {fname:40s} {kb} KB")
print(f"\n➡  Próximo passo: python export_to_tfjs.py")
