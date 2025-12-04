import cv2
import mediapipe as mp
import math  # Necesitaremos la librería de matemáticas para calcular la distancia

# --- CONFIGURACIÓN ---
alpha = 0.6  # Factor de suavizado que te gustó
PINCH_THRESHOLD = 20  # Umbral 30 de distancia en píxeles para detectar el pellizco. ¡AJUSTA ESTE VALOR!

# Variables para el suavizado del índice
smoothed_ix, smoothed_iy = None, None
# Variables para el suavizado del pulgar
smoothed_tx, smoothed_ty = None, None
# -------------------------------------------------------------

# Inicialización de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(1)  # O el índice de tu cámara

with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # 1. OBTENER Y SUAVIZAR EL DEDO ÍNDICE
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            raw_ix, raw_iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            if smoothed_ix is None:
                smoothed_ix, smoothed_iy = raw_ix, raw_iy
            else:
                smoothed_ix = int(alpha * raw_ix + (1 - alpha) * smoothed_ix)
                smoothed_iy = int(alpha * raw_iy + (1 - alpha) * smoothed_iy)

            # 2. OBTENER Y SUAVIZAR EL DEDO PULGAR
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            raw_tx, raw_ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
            if smoothed_tx is None:
                smoothed_tx, smoothed_ty = raw_tx, raw_ty
            else:
                smoothed_tx = int(alpha * raw_tx + (1 - alpha) * smoothed_tx)
                smoothed_ty = int(alpha * raw_ty + (1 - alpha) * smoothed_ty)

            # 3. CALCULAR LA DISTANCIA
            distance = math.dist((smoothed_ix, smoothed_iy), (smoothed_tx, smoothed_ty))
            print(f"Distancia: {distance:.2f}")  # Imprime la distancia para calibrar el umbral

            # 4. DETECTAR EL GESTO Y DAR FEEDBACK
            pinch_active = distance < PINCH_THRESHOLD

            # Cambia el color del círculo según el gesto
            color_index = (255, 0, 255) if pinch_active else (0, 255, 0)  # Morado si hay pellizco, si no verde
            color_thumb = (255, 0, 255) if pinch_active else (0, 255, 255)  # Morado si hay pellizco, si no amarillo

            if pinch_active:
                # Dibuja una línea gruesa y muestra texto cuando el gesto está activo
                cv2.line(frame, (smoothed_ix, smoothed_iy), (smoothed_tx, smoothed_ty), (0, 255, 0), 3)
                cv2.putText(frame, 'Captura!', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 5. DIBUJAR TODO
            cv2.circle(frame, (smoothed_ix, smoothed_iy), 10, color_index, cv2.FILLED)
            cv2.circle(frame, (smoothed_tx, smoothed_ty), 10, color_thumb, cv2.FILLED)

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        else:
            # Si no se detecta ninguna mano, reiniciamos los filtros
            smoothed_ix, smoothed_iy = None, None
            smoothed_tx, smoothed_ty = None, None

        cv2.imshow('Detector de Gestos', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()