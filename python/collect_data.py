"""
python/collect_data.py
══════════════════════════════════════════════════════════
ETAPA 1 — Coleta de dados de landmarks com MediaPipe.

Vocabulário: Olá | Sim | Não  (3 sinais)

Uso:
    cd python/
    python collect_data.py

Controles (janela da câmera):
    Tecla 1   → Seleciona "Olá"
    Tecla 2   → Seleciona "Sim"
    Tecla 3   → Seleciona "Não"
    SPACE     → Grava 1 amostra (segure o sinal ~1 segundo)
    Q         → Encerra e salva o dataset

Requisitos:
    pip install mediapipe opencv-python numpy pandas
══════════════════════════════════════════════════════════
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

# ── Configuração ───────────────────────────────────────────────────
SIGNS = {
    '1': 'Ola',
    '2': 'Sim',
    '3': 'Nao',
}

SEQ_LENGTH      = 30      # frames por amostra
SAMPLES_PER_SIGN = 150    # amostras por sinal (mín. 100 para bom resultado)
OUTPUT_CSV      = '../data/landmarks_dataset.csv'
os.makedirs('../data', exist_ok=True)

# ── MediaPipe ──────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
detector   = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.70,
    min_tracking_confidence=0.55,
)

# ── Estado ────────────────────────────────────────────────────────
current_sign   = None
recording      = False
frame_buffer   = []
all_sequences  = []
count = {s: 0 for s in SIGNS.values()}


def extract_features(landmarks):
    """63 floats normalizados pelo pulso (landmark 0)."""
    wrist = landmarks[0]
    return [val
            for lm in landmarks
            for val in (lm.x - wrist.x, lm.y - wrist.y, lm.z)]


def draw_hud(frame, sign, rec, buf_len):
    h, w = frame.shape[:2]

    # Faixa superior
    cv2.rectangle(frame, (0, 0), (w, 90), (10, 10, 18), -1)

    # Status e sinal
    if rec:
        msg, cor = f"GRAVANDO  {buf_len}/{SEQ_LENGTH}", (70, 220, 70)
    elif sign:
        msg, cor = "Pronto — SPACE para gravar", (200, 200, 200)
    else:
        msg, cor = "Pressione 1, 2 ou 3 para selecionar um sinal", (130, 130, 130)

    cv2.putText(frame, msg, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, cor, 2)
    cv2.putText(frame, f"Sinal: {sign or '---'}", (16, 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 170, 210), 1)

    # Contador por sinal (canto superior direito)
    x_off = w - 200
    for i, (label, n) in enumerate(count.items()):
        pct  = int((n / SAMPLES_PER_SIGN) * 120)
        y    = 28 + i * 22
        cv2.rectangle(frame, (x_off, y - 12), (x_off + 120, y - 4), (40, 40, 40), -1)
        cv2.rectangle(frame, (x_off, y - 12), (x_off + pct,  y - 4),
                      (70, 200, 70) if label == sign else (60, 60, 90), -1)
        cv2.putText(frame, f"{label}: {n}/{SAMPLES_PER_SIGN}",
                    (x_off + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    # Rodapé
    cv2.rectangle(frame, (0, h - 44), (w, h), (10, 10, 18), -1)
    cv2.putText(frame, "1/2/3: sinal  |  SPACE: gravar  |  Q: sair e salvar",
                (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 90, 90), 1)

    # Barra de progresso da gravação atual
    if rec and SEQ_LENGTH:
        prog = int((buf_len / SEQ_LENGTH) * (w - 40))
        cv2.rectangle(frame, (20, h - 56), (w - 20, h - 48), (40, 40, 40), -1)
        cv2.rectangle(frame, (20, h - 56), (20 + prog, h - 48), (70, 220, 70), -1)


# ── Loop ──────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\n🤟 Coletor de Dados — LibrasAI (3 sinais)")
print("─" * 44)
print("  Tecla 1 → Olá   |  Tecla 2 → Sim   |  Tecla 3 → Não")
print(f"\n  Meta: {SAMPLES_PER_SIGN} amostras por sinal")
print("  Dica: varie o ângulo, distância e iluminação para robustez.\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame   = cv2.flip(frame, 1)
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result  = detector.process(rgb)

    hand_ok = bool(result.multi_hand_landmarks)

    if hand_ok:
        lms = result.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(
            frame, lms, mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(124, 111, 247), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(74,  222, 128), thickness=2))

        if recording and current_sign:
            frame_buffer.append(extract_features(lms.landmark))

            if len(frame_buffer) >= SEQ_LENGTH:
                # Amostra completa
                all_sequences.append((list(frame_buffer), current_sign))
                count[current_sign] += 1
                frame_buffer.clear()
                recording = False

                n   = count[current_sign]
                bar = "█" * n + "░" * (SAMPLES_PER_SIGN - n)
                print(f"\r  {current_sign:6s} [{bar}] {n}/{SAMPLES_PER_SIGN}", end="", flush=True)

                if n >= SAMPLES_PER_SIGN:
                    print(f"\n  ✅ {current_sign} completo!")

    elif recording:
        frame_buffer.clear()
        recording = False
        print("\n  ⚠ Mão saiu — tente novamente.")

    draw_hud(frame, current_sign, recording, len(frame_buffer))
    cv2.imshow("Coletor LibrasAI  |  Q para sair", frame)

    key = chr(cv2.waitKey(1) & 0xFF)

    if key in SIGNS:
        current_sign = SIGNS[key]
        frame_buffer.clear()
        recording    = False
        print(f"\n\n📍 Sinal: {current_sign}  ({count[current_sign]}/{SAMPLES_PER_SIGN})")

    elif key == ' ' and current_sign and not recording:
        if not hand_ok:
            print("\n  ⚠ Posicione a mão na câmera antes de gravar.")
        elif count[current_sign] >= SAMPLES_PER_SIGN:
            print(f"\n  ℹ {current_sign} já está completo.")
        else:
            recording = True
            frame_buffer.clear()

    elif key == 'q':
        break

print()
cap.release()
cv2.destroyAllWindows()

# ── Salvar CSV ────────────────────────────────────────────────────
if not all_sequences:
    print("⚠ Nenhuma amostra coletada.")
    exit()

print(f"\n💾 Salvando {len(all_sequences)} amostras...")

rows = []
for frames, label in all_sequences:
    flat = []
    for f in frames:
        flat.extend(f)
    # Garante exatamente SEQ_LENGTH * 63 colunas
    flat = (flat + [0.0] * (SEQ_LENGTH * 63))[:SEQ_LENGTH * 63]
    flat.append(label)
    rows.append(flat)

cols = [f"f{i}" for i in range(SEQ_LENGTH * 63)] + ["label"]
df   = pd.DataFrame(rows, columns=cols)
df.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Salvo em: {OUTPUT_CSV}")
print(f"\n   Distribuição final:")
for s, n in count.items():
    print(f"     {s:6s}  {n} amostras")
print(f"\n➡  Próximo passo: python train_model.py")
