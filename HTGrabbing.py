import cv2
import mediapipe as mp
import math

# --- CONFIGURACIÓN GENERAL ---
alpha = 0.6
PINCH_THRESHOLD = 20  # Tu umbral calibrado

# --- CONFIGURACIÓN DEL OBJETO ARRASTRABLE ---
rect_x, rect_y = 200, 200  # Posición inicial del rectángulo
rect_w, rect_h = 100, 100  # Ancho y alto del rectángulo
is_dragging = False  # Estado: ¿estamos arrastrando el objeto?
offset_x, offset_y = 0, 0  # Desplazamiento para un arrastre natural

# --- VARIABLES DE SUAVIZADO ---
smoothed_ix, smoothed_iy = None, None
smoothed_tx, smoothed_ty = None, None

# --- INICIALIZACIÓN DE MEDIAPIPE ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(1)

with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # 1. OBTENER Y SUAVIZAR PUNTOS (ÍNDICE Y PULGAR)
            # (Esta parte del código es la misma que antes)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            raw_ix, raw_iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            if smoothed_ix is None:
                smoothed_ix, smoothed_iy = raw_ix, raw_iy
            else:
                smoothed_ix = int(alpha * raw_ix + (1 - alpha) * smoothed_ix)
                smoothed_iy = int(alpha * raw_iy + (1 - alpha) * smoothed_iy)

            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            raw_tx, raw_ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
            if smoothed_tx is None:
                smoothed_tx, smoothed_ty = raw_tx, raw_ty
            else:
                smoothed_tx = int(alpha * raw_tx + (1 - alpha) * smoothed_tx)
                smoothed_ty = int(alpha * raw_ty + (1 - alpha) * smoothed_ty)

            # 2. DETECTAR EL GESTO DE PELLIZCO
            distance = math.dist((smoothed_ix, smoothed_iy), (smoothed_tx, smoothed_ty))
            pinch_active = distance < PINCH_THRESHOLD

            # --- 3. LÓGICA DE INTERACCIÓN (AGARRAR Y ARRASTRAR) ---

            # Comprobar si el dedo índice está sobre el rectángulo
            is_over_rect = rect_x < smoothed_ix < rect_x + rect_w and rect_y < smoothed_iy < rect_y + rect_h

            if is_over_rect and pinch_active and not is_dragging:
                # INICIO DEL ARRASTRE
                is_dragging = True
                # Calcular el desplazamiento para que el arrastre no salte
                offset_x = smoothed_ix - rect_x
                offset_y = smoothed_iy - rect_y

            if is_dragging:
                # MIENTRAS SE ARRASTRA
                rect_x = smoothed_ix - offset_x
                rect_y = smoothed_iy - offset_y

            if not pinch_active:
                # FIN DEL ARRASTRE
                is_dragging = False

            # --- 4. DIBUJAR TODO EN LA PANTALLA ---

            # Dibujar el rectángulo. Cambia de color si lo estamos arrastrando.
            rect_color = (255, 100, 100) if is_dragging else (255, 0, 0)  # Cian si se arrastra, si no Azul
            cv2.rectangle(frame, (rect_x, rect_y), (rect_x + rect_w, rect_y + rect_h), rect_color, cv2.FILLED)

            # (El resto del código de dibujo es el mismo)
            color_index = (255, 0, 255) if pinch_active else (0, 255, 0)
            cv2.circle(frame, (smoothed_ix, smoothed_iy), 10, color_index, cv2.FILLED)
            cv2.circle(frame, (smoothed_tx, smoothed_ty), 10, (0, 255, 255), cv2.FILLED)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        else:
            # Si se pierde la mano, se suelta el objeto
            is_dragging = False
            smoothed_ix, smoothed_iy = None, None
            smoothed_tx, smoothed_ty = None, None

        cv2.imshow('Drag and Drop AR', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()