import cv2
import mediapipe as mp
import math
import pyautogui
import numpy as np

# --- AJUSTES DE RENDIMIENTO Y CONTROL ---
alpha = 0.6 
CLICK_THRESHOLD = 25
FRAME_PADDING = 100

pyautogui.PAUSE = 0

# --- NUEVO: VARIABLE DE ESTADO PARA EL ARRASTRE ---
is_dragging = False

# --- INICIALIZACIÓN DE LIBRERÍAS ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

screen_w, screen_h = pyautogui.size()

# Variables de suavizado para los 3 dedos
smoothed_ix, smoothed_iy = None, None
smoothed_tx, smoothed_ty = None, None
smoothed_mx, smoothed_my = None, None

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
            
            # 1. OBTENER Y SUAVIZAR LOS 3 PUNTOS (igual que antes)
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            raw_ix, raw_iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            if smoothed_ix is None: smoothed_ix, smoothed_iy = raw_ix, raw_iy
            else:
                smoothed_ix = int(alpha * raw_ix + (1 - alpha) * smoothed_ix)
                smoothed_iy = int(alpha * raw_iy + (1 - alpha) * smoothed_iy)

            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            raw_tx, raw_ty = int(thumb_tip.x * w), int(thumb_tip.y * h)
            if smoothed_tx is None: smoothed_tx, smoothed_ty = raw_tx, raw_ty
            else:
                smoothed_tx = int(alpha * raw_tx + (1 - alpha) * smoothed_tx)
                smoothed_ty = int(alpha * raw_ty + (1 - alpha) * smoothed_ty)

            middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            raw_mx, raw_my = int(middle_finger_tip.x * w), int(middle_finger_tip.y * h)
            if smoothed_mx is None: smoothed_mx, smoothed_my = raw_mx, raw_my
            else:
                smoothed_mx = int(alpha * raw_mx + (1 - alpha) * smoothed_mx)
                smoothed_my = int(alpha * raw_my + (1 - alpha) * smoothed_my)

            # 2. LÓGICA DE CONTROL DEL MOUSE (MOVIMIENTO)
            mouse_x = np.interp(smoothed_ix, (FRAME_PADDING, w - FRAME_PADDING), (0, screen_w))
            mouse_y = np.interp(smoothed_iy, (FRAME_PADDING, h - FRAME_PADDING), (0, screen_h))
            pyautogui.moveTo(mouse_x, mouse_y)
            
            # --- 3. NUEVA LÓGICA DE ARRASTRAR Y SOLTAR ---
            distance = math.dist((smoothed_mx, smoothed_my), (smoothed_tx, smoothed_ty))
            click_active = distance < CLICK_THRESHOLD
            
            # Si el pellizco está activo y NO estábamos arrastrando...
            if click_active and not is_dragging:
                is_dragging = True # ...empezamos a arrastrar
                pyautogui.mouseDown()
                print("Drag Iniciado (Mouse Down)")
            
            # Si el pellizco NO está activo y SÍ estábamos arrastrando...
            elif not click_active and is_dragging:
                is_dragging = False # ...soltamos
                pyautogui.mouseUp()
                print("Drag Finalizado (Mouse Up)")

            # --- 4. DIBUJAR FEEDBACK VISUAL MEJORADO ---
            # El puntero (índice) cambia a cian para mostrar que estamos en modo arrastre
            color_pointer = (255, 255, 0) if is_dragging else (0, 255, 0) # Cian si arrastra, si no Verde
            cv2.circle(frame, (smoothed_ix, smoothed_iy), 15, color_pointer, cv2.FILLED)
            
            # El activador (medio) se vuelve rojo para mostrar que el pellizco está activo
            color_activator = (0, 0, 255) if click_active else (255, 0, 255) # Rojo si pellizca, si no Morado
            cv2.circle(frame, (smoothed_mx, smoothed_my), 10, color_activator, cv2.FILLED)
            cv2.circle(frame, (smoothed_tx, smoothed_ty), 10, (0, 255, 255), cv2.FILLED)
            
        else:
            # Medida de seguridad: si se pierde la mano, asegurarse de soltar el clic
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            
            smoothed_ix, smoothed_iy = None, None
            smoothed_tx, smoothed_ty = None, None
            smoothed_mx, smoothed_my = None, None

        cv2.imshow('Controlador Drag & Drop', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()