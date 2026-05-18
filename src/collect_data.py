import time
import cv2
import mediapipe as mp
import csv
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Configuración ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GESTOS = ["cero", "uno", "dos", "tres", "cuatro", "cinco"]
MUESTRAS_POR_GESTO = 600   # ajusta según necesites
CUENTA_REGRESIVA   = 3     # segundos antes de empezar a grabar
DATA_PATH          = os.path.join(BASE_DIR, "..", "data", "data.csv")

COLORES = {
    "grabando":  (0, 200, 80),
    "esperando": (0, 165, 255),
    "completo":  (200, 200, 200),
}
# ───────────────────────────────────────────────────────────

base_options = python.BaseOptions(
    model_asset_path=os.path.join(BASE_DIR, "..", "models", "hand_landmarker.task")
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

# Contar muestras existentes por gesto para no repetir
conteo_existente = {g: 0 for g in GESTOS}
if os.path.exists(DATA_PATH):
    with open(DATA_PATH, newline="") as f:
        for row in csv.reader(f):
            if row and row[-1] in conteo_existente:
                conteo_existente[row[-1]] += 1

print("\nMuestras existentes:")
for g, c in conteo_existente.items():
    print(f"  {g}: {c}")
print()

CONEXIONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

def dibujar_landmarks(frame, hand_landmarks):
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for a, b in CONEXIONES:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 1, cv2.LINE_AA)
    for cx, cy in pts:
        cv2.circle(frame, (cx, cy), 5, (0, 230, 100), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)

PANEL_W = 190

def _txt(frame, txt, pos, escala, color, grosor=1):
    cv2.putText(frame, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)

def dibujar_ui(frame, gesto, recolectadas, total, fase, cuenta):
    h, w, _ = frame.shape
    color = COLORES["grabando"] if fase == "grabando" else COLORES["esperando"]
    overlay = frame.copy()

    # Barra superior
    cv2.rectangle(overlay, (0, 0), (w, 64), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    _txt(frame, f"Gesto: {gesto.upper()}", (14, 26), 0.80, color, 2)
    if fase == "grabando":
        _txt(frame, "\u25cf REC", (w - PANEL_W - 65, 26), 0.60, COLORES["grabando"], 2)

    bx, by, bh = 14, 42, 10
    bw = w - PANEL_W - 28
    prog = int(bw * recolectadas / max(total, 1))
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (50, 50, 50), -1)
    cv2.rectangle(frame, (bx, by), (bx + prog, by + bh), color, -1)
    _txt(frame, f"{recolectadas}/{total}", (bx + bw + 6, by + bh), 0.42, (180, 180, 180))

    # Panel lateral
    px = w - PANEL_W
    panel = frame.copy()
    cv2.rectangle(panel, (px, 0), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(panel, 0.85, frame, 0.15, 0, frame)
    cv2.line(frame, (px, 0), (px, h), (50, 50, 50), 1)

    _txt(frame, "GESTOS", (px + 10, 26), 0.52, (130, 130, 130))
    cv2.line(frame, (px + 8, 34), (w - 8, 34), (50, 50, 50), 1)

    for i, g in enumerate(GESTOS):
        completo = conteo_existente[g] >= MUESTRAS_POR_GESTO
        activo   = g == gesto
        gy = 58 + i * 30
        if activo:
            cv2.rectangle(frame, (px + 4, gy - 14), (w - 4, gy + 8), (35, 35, 35), -1)
            gc, grosor = color, 2
        elif completo:
            gc, grosor = COLORES["completo"], 1
        else:
            gc, grosor = (70, 70, 70), 1
        prefijo = "> " if activo else ("v " if completo else "  ")
        _txt(frame, f"{prefijo}{g.upper()}", (px + 10, gy), 0.50, gc, grosor)

    # Cuenta regresiva
    if fase == "cuenta":
        cx_mid = (w - PANEL_W) // 2
        cv2.rectangle(frame, (cx_mid - 65, h // 2 - 72), (cx_mid + 65, h // 2 + 22), (20, 20, 20), -1)
        cv2.rectangle(frame, (cx_mid - 65, h // 2 - 72), (cx_mid + 65, h // 2 + 22), COLORES["esperando"], 2)
        _txt(frame, str(cuenta), (cx_mid - 24, h // 2 + 12), 3.0, COLORES["esperando"], 6)
        _txt(frame, "Prepara el gesto", (cx_mid - 95, h // 2 + 52), 0.58, (200, 200, 200))

    # Instruccion inferior
    _txt(frame, "ESC salir  |  SPACE saltar", (14, h - 10), 0.40, (75, 75, 75))


with open(DATA_PATH, mode="a", newline="") as f:
    writer = csv.writer(f)

    for gesto in GESTOS:
        ya_tiene = conteo_existente[gesto]
        faltan   = MUESTRAS_POR_GESTO - ya_tiene

        if faltan <= 0:
            print(f"✓ '{gesto}' ya tiene {ya_tiene} muestras, saltando.")
            continue

        print(f"\n→ Recolectando '{gesto}' ({faltan} muestras restantes)")

        # ── Cuenta regresiva ──
        inicio_cuenta = time.time()
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            transcurrido = time.time() - inicio_cuenta
            restante = int(CUENTA_REGRESIVA - transcurrido) + 1

            dibujar_ui(frame, gesto, 0, faltan, "cuenta", restante)
            cv2.imshow("Recolección de datos", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cap.release()
                cv2.destroyAllWindows()
                exit()

            if transcurrido >= CUENTA_REGRESIVA:
                break

        # ── Grabación ──
        recolectadas = 0
        while recolectadas < faltan:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = int(time.time() * 1000)
            result = detector.detect_for_video(mp_image, timestamp)

            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    row = []
                    for lm in hand_landmarks:
                        row.extend([lm.x, lm.y, lm.z])
                    row.append(gesto)
                    writer.writerow(row)
                    recolectadas += 1
                    dibujar_landmarks(frame, hand_landmarks)

            dibujar_ui(frame, gesto, recolectadas, faltan, "grabando", 0)
            cv2.imshow("Recolección de datos", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cap.release()
                cv2.destroyAllWindows()
                exit()
            if key == 32:  # SPACE = saltar gesto
                print(f"  Saltado con {recolectadas} muestras.")
                break

        print(f"  ✓ '{gesto}' completado ({recolectadas} nuevas muestras)")

cap.release()
cv2.destroyAllWindows()
print("\n✓ Recolección finalizada.")
