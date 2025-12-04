import cv2
import mediapipe as mp

# Inicializa los módulos de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Inicia la captura de video desde la webcam
cap = cv2.VideoCapture(1)

# Configura la instancia de MediaPipe Hands
# max_num_hands=1 para empezar de forma más simple
with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Voltea la imagen horizontalmente para un efecto espejo
        frame = cv2.flip(frame, 1)

        # Convierte la imagen a RGB para MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Procesa la imagen y detecta las manos
        results = hands.process(image_rgb)

        # Dibuja los landmarks de la mano si se detecta alguna
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                # Obtener las coordenadas del landmark 8 (punta del índice)
                index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

                # Las coordenadas están normalizadas (de 0 a 1). Las convertimos a píxeles.
                h, w, c = frame.shape
                cx, cy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)

                # Imprimir las coordenadas en la consola
                print(f"Punta del Índice (x, y): ({cx}, {cy})")

                # Opcional: Dibuja un círculo verde en la punta del dedo para verificar
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), cv2.FILLED)

                # Dibuja el esqueleto de la mano como antes
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS)

        # Muestra el resultado
        cv2.imshow('Hand Tracker - Fase 1', frame)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
