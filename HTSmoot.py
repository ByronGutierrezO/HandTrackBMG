import cv2
import mediapipe as mp

# --- CONFIGURACIÓN DEL FILTRO DE SUAVIZADO (MÉTODO MEJORADO) ---
alpha = 0.6  # Factor de suavizado (0 < alpha < 1). Más pequeño = más suave.
# Usaremos 'None' para saber si es la primera detección
smoothed_cx, smoothed_cy = None, None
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
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        # Variable para guardar las coordenadas crudas de este fotograma
        raw_cx, raw_cy = None, None

        if results.multi_hand_landmarks:
            # Asumimos que solo hay una mano por la configuración de mp.hands
            hand_landmarks = results.multi_hand_landmarks[0]

            # 1. Obtener las coordenadas "crudas" (con jitter)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            h, w, c = frame.shape
            raw_cx, raw_cy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)

            # 2. Aplicar el filtro de suavizado
            if smoothed_cx is None:
                # Si es la primera vez que detectamos la mano, la posición suavizada es la actual
                smoothed_cx, smoothed_cy = raw_cx, raw_cy
            else:
                # Aplicar la fórmula de la Media Móvil Exponencial
                smoothed_cx = int(alpha * raw_cx + (1 - alpha) * smoothed_cx)
                smoothed_cy = int(alpha * raw_cy + (1 - alpha) * smoothed_cy)

            # Imprimir ambas coordenadas para comparar
            print(f"Punta del Índice (Crudo): ({raw_cx}, {raw_cy}) | (Suavizado): ({smoothed_cx}, {smoothed_cy})")

            # 3. Dibujar para visualizar la diferencia
            # Dibuja la posición cruda como un pequeño círculo rojo (con jitter)
            cv2.circle(frame, (raw_cx, raw_cy), 5, (0, 0, 255), cv2.FILLED)
            # Dibuja la posición suavizada como un círculo verde más grande (estable)
            cv2.circle(frame, (smoothed_cx, smoothed_cy), 10, (0, 255, 0), cv2.FILLED)

            # Dibuja el esqueleto de la mano
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS)
        else:
            # Si no se detecta ninguna mano, reiniciamos el filtro
            smoothed_cx, smoothed_cy = None, None

        cv2.imshow('Hand Tracker - Suavizado', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()