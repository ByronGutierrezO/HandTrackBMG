import cv2
import mediapipe as mp
import math
import pyautogui
import numpy as np
import time

# --- AJUSTES GENERALES Y DE CONTROL ---
alpha = 0.6 
CLICK_THRESHOLD = 25
FRAME_PADDING = 100

# --- CONFIGURACIÓN DE SALIDA SEGURA ---
pyautogui.FAILSAFE = False
EXIT_CORNER_THRESHOLD = 50
EXIT_HOLD_DURATION = 4.0
corner_entry_time = None

# --- ESTADO DEL CONTROLADOR ---
is_dragging = False

# --- INICIALIZACIÓN DE LIBRERÍAS ---
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

screen_w, screen_h = pyautogui.size()
pyautogui.PAUSE = 0

# --- NUEVO: VARIABLES DE SUAVIZADO PARA LA PALMA Y DEDOS DE CLIC ---
smoothed_px, smoothed_py = None, None # Palma (Pointer)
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
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # --- 1. NUEVO: OBTENER Y SUAVIZAR EL CENTRO DE LA PALMA ---
            wrist_landmark = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
            index_mcp_landmark = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
            
            # Calculamos el centro de la palma como el promedio de la muñeca y la base del índice
            raw_px = int(((wrist_landmark.x + index_mcp_landmark.x) / 2) * w)
            raw_py = int(((wrist_landmark.y + index_mcp_landmark.y) / 2) * h)

            if smoothed_px is None: smoothed_px, smoothed_py = raw_px, raw_py
            else:
                smoothed_px = int(alpha * raw_px + (1 - alpha) * smoothed_px)
                smoothed_py = int(alpha * raw_py + (1 - alpha) * smoothed_py)

            # --- 2. OBTENER Y SUAVIZAR DEDOS PARA EL CLIC (igual que antes) ---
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

            # --- 3. CAMBIO: LÓGICA DE CONTROL DEL MOUSE AHORA USA LA PALMA ---
            mouse_x = np.interp(smoothed_px, (FRAME_PADDING, w - FRAME_PADDING), (0, screen_w))
            mouse_y = np.interp(smoothed_py, (FRAME_PADDING, h - FRAME_PADDING), (0, screen_h))
            pyautogui.moveTo(mouse_x, mouse_y)
            
            # La lógica de clic y arrastre no cambia
            distance = math.dist((smoothed_mx, smoothed_my), (smoothed_tx, smoothed_ty))
            click_active = distance < CLICK_THRESHOLD
            
            if click_active and not is_dragging:
                is_dragging = True
                pyautogui.mouseDown()
            elif not click_active and is_dragging:
                is_dragging = False
                pyautogui.mouseUp()

            # La lógica de salida segura no cambia
            in_exit_zone = mouse_x > screen_w - EXIT_CORNER_THRESHOLD and mouse_y < EXIT_CORNER_THRESHOLD
            if in_exit_zone:
                if corner_entry_time is None: corner_entry_time = time.time()
                elapsed_time = time.time() - corner_entry_time
                remaining_time = EXIT_HOLD_DURATION - elapsed_time
                cv2.putText(frame, f"SALIENDO EN {int(remaining_time)+1}...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                if elapsed_time >= EXIT_HOLD_DURATION: break
            else:
                corner_entry_time = None

            # --- 4. CAMBIO: DIBUJAR FEEDBACK VISUAL ---
            # El puntero ahora está en la palma
            color_pointer = (255, 255, 0) if is_dragging else (0, 255, 0)
            cv2.circle(frame, (smoothed_px, smoothed_py), 20, color_pointer, cv2.FILLED) # Más grande para que destaque
            
            # Los activadores de clic siguen en los dedos
            color_activator = (0, 0, 255) if click_active else (255, 0, 255)
            cv2.circle(frame, (smoothed_mx, smoothed_my), 10, color_activator, cv2.FILLED)
            cv2.circle(frame, (smoothed_tx, smoothed_ty), 10, (0, 255, 255), cv2.FILLED)

        else:
            if is_dragging: pyautogui.mouseUp(); is_dragging = False
            smoothed_px, smoothed_py = None, None
            smoothed_tx, smoothed_ty = None, None
            smoothed_mx, smoothed_my = None, None
            corner_entry_time = None

        cv2.imshow('Controlador de Palma PRO', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()