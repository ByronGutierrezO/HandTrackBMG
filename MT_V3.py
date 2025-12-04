import cv2
import mediapipe as mp
import math
import pyautogui
import numpy as np

# --- AJUSTES DE RENDIMIENTO Y CONTROL ---
alpha = 0.6 
# --- NUEVO: UMBRAL PARA EL CLIC DEL DEDO MEDIO ---
CLICK_THRESHOLD = 25 # Este es el umbral para el pellizco Medio-Pulgar. ¡Necesitará calibración!
FRAME_PADDING = 100

pyautogui.PAUSE = 0

# --- ESTADO DEL CONTROLADOR ---
click_lock = False

# --- INICIALIZACIÓN DE LIBRERÍAS ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

screen_w, screen_h = pyautogui.size()

# --- NUEVO: VARIABLES DE SUAVIZADO PARA LOS 3 DEDOS ---
smoothed_ix, smoothed_iy = None, None # Índice
smoothed_tx, smoothed_ty = None, None # Pulgar (Thumb)
smoothed_mx, smoothed_my = None, None # Medio (Middle)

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
        
        cv2.rectangle(frame, (FRAME_PADDING, FRAME_PADDING), (w - FRAME_PADDING, h - FRAME_PADDING), (255, 255, 0), 2)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # --- 1. OBTENER Y SUAVIZAR LOS 3 PUNTOS ---
            # Dedo Índice (Solo para apuntar)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            raw_ix, raw_iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            if smoothed_ix is None: smoothed_ix, smoothed_iy = raw_ix, raw_iy
            else:
                smoothed_ix = int(alpha * raw_ix + (1 - alpha) * smoothed_ix)
                smoothed_iy = int(alpha * raw_iy + (1 - alpha) * smoothed_iy)

            # Dedo Pulgar (Parte del gesto de clic)
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            raw_tx, raw_ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
            if smoothed_tx is None: smoothed_tx, smoothed_ty = raw_tx, raw_ty
            else:
                smoothed_tx = int(alpha * raw_tx + (1 - alpha) * smoothed_tx)
                smoothed_ty = int(alpha * raw_ty + (1 - alpha) * smoothed_ty)

            # --- NUEVO: Dedo Medio (Parte del gesto de clic) ---
            middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            raw_mx, raw_my = int(middle_finger_tip.x * w), int(middle_finger_tip.y * h)
            if smoothed_mx is None: smoothed_mx, smoothed_my = raw_mx, raw_my
            else:
                smoothed_mx = int(alpha * raw_mx + (1 - alpha) * smoothed_mx)
                smoothed_my = int(alpha * raw_my + (1 - alpha) * smoothed_my)

            # --- 2. LÓGICA DE CONTROL DEL MOUSE ---
            # El movimiento del mouse AHORA SOLO DEPENDE DEL DEDO ÍNDICE
            mouse_x = np.interp(smoothed_ix, (FRAME_PADDING, w - FRAME_PADDING), (0, screen_w))
            mouse_y = np.interp(smoothed_iy, (FRAME_PADDING, h - FRAME_PADDING), (0, screen_h))
            pyautogui.moveTo(mouse_x, mouse_y)
            
            # --- CAMBIO: La lógica de clic AHORA USA EL DEDO MEDIO Y EL PULGAR ---
            distance = math.dist((smoothed_mx, smoothed_my), (smoothed_tx, smoothed_ty))
            click_active = distance < CLICK_THRESHOLD
            
            if click_active and not click_lock:
                pyautogui.click()
                print("¡CLIC ESTABLE!")
                click_lock = True
            
            if not click_active:
                click_lock = False

            # --- 3. DIBUJAR FEEDBACK VISUAL MEJORADO ---
            # El círculo del índice es el puntero (verde)
            cv2.circle(frame, (smoothed_ix, smoothed_iy), 15, (0, 255, 0), cv2.FILLED)
            # El círculo del medio cambia a rojo para indicar el clic
            color_middle = (0, 0, 255) if click_active else (255, 0, 255) # Rojo si hay clic, si no morado
            cv2.circle(frame, (smoothed_mx, smoothed_my), 10, color_middle, cv2.FILLED)
            cv2.circle(frame, (smoothed_tx, smoothed_ty), 10, (0, 255, 255), cv2.FILLED)
            
        else:
            smoothed_ix, smoothed_iy = None, None
            smoothed_tx, smoothed_ty = None, None
            smoothed_mx, smoothed_my = None, None

        cv2.imshow('Controlador de Clic Estable', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()