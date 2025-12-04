# 06_mocap_sender.py

import cv2
import numpy as np
import mediapipe as mp
import socket # <-- La librería para comunicación

# --- CONFIGURACIÓN DE RED ---
# La IP de tu propia máquina. 'localhost' o '127.0.0.1' funciona siempre.
UDP_IP = "192.168.0.166" 
UDP_PORT = 9999 # Un puerto libre. Puedes usar este.

# Crear el socket UDP
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f"Enviando datos a {UDP_IP}:{UDP_PORT}")

# --- (El resto del código es casi idéntico al anterior) ---

def resize_and_crop(image, target_resolution):
    # ... (copia y pega la función resize_and_crop de los scripts anteriores) ...
    target_w, target_h = target_resolution
    h, w, _ = image.shape
    target_aspect, image_aspect = target_w / target_h, w / h
    if image_aspect > target_aspect:
        new_h, new_w = target_h, int(target_h * image_aspect)
        resized = cv2.resize(image, (new_w, new_h))
        crop_x = (new_w - target_w) // 2
        return resized[:, crop_x:crop_x + target_w]
    else:
        new_w, new_h = target_w, int(target_w / image_aspect)
        resized = cv2.resize(image, (new_w, new_h))
        crop_y = (new_h - target_h) // 2
        return resized[crop_y:crop_y + target_h, :]

try:
    calibration = np.load("calibration_data.npz")
    mtxL, distL, mtxR, distR, R, T = [calibration[f] for f in ['mtxL', 'distL', 'mtxR', 'distR', 'R', 'T']]
    w, h = tuple(calibration['image_size'])
    TARGET_RESOLUTION = (w, h)
except FileNotFoundError:
    print("Error: 'calibration_data.npz' no encontrado.")
    exit()

LEFT_CAMERA_PORT, RIGHT_CAMERA_PORT = 0, 1
FLIP_LEFT_CAMERA, FLIP_RIGHT_CAMERA = False, True
SMOOTHING_FACTOR = 0.4 # Un poco más de suavizado puede ser bueno para la animación

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
P1 = mtxL @ np.hstack((np.eye(3), np.zeros((3, 1))))
P2 = mtxR @ np.hstack((R, T))
capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)

smoothed_points_3d = None

while True:
    retL, frameL = capL.read()
    retR, frameR = capR.read()
    if not retL or not retR: break
    
    if FLIP_LEFT_CAMERA: frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA: frameR = cv2.flip(frameR, 1)
    frameL, frameR = resize_and_crop(frameL, TARGET_RESOLUTION), resize_and_crop(frameR, TARGET_RESOLUTION)

    resultsL = pose.process(cv2.cvtColor(frameL, cv2.COLOR_BGR2RGB))
    resultsR = pose.process(cv2.cvtColor(frameR, cv2.COLOR_BGR2RGB))
    
    if resultsL.pose_landmarks and resultsR.pose_landmarks:
        # ... (Toda la lógica de triangulación y suavizado es la misma) ...
        landmarksL, landmarksR = resultsL.pose_landmarks.landmark, resultsR.pose_landmarks.landmark
        points_2d_L = np.array([[lm.x * w, lm.y * h] for lm in landmarksL], dtype=np.float32)
        points_2d_R = np.array([[lm.x * w, lm.y * h] for lm in landmarksR], dtype=np.float32)
        
        points_4d_hom = cv2.triangulatePoints(P1, P2, points_2d_L.T, points_2d_R.T)
        raw_points_3d = (points_4d_hom[:3, :] / points_4d_hom[3, :]).T

        if not np.any(np.isinf(raw_points_3d)) and not np.any(np.isnan(raw_points_3d)):
            if smoothed_points_3d is None:
                smoothed_points_3d = raw_points_3d
            else:
                smoothed_points_3d = SMOOTHING_FACTOR * raw_points_3d + (1 - SMOOTHING_FACTOR) * smoothed_points_3d
            
            # Preparar datos para enviar
            # Invertimos el eje Y y reescalamos para que se vea bien en Blender
            # ¡Experimenta con el factor de escala!
            scale_factor = 5.0 
            data_to_send = smoothed_points_3d.copy()
            data_to_send[:, 1] *= -1 # Invertir Y
            data_to_send *= scale_factor

            # Convertir el array de numpy a bytes y enviarlo
            sock.sendto(data_to_send.tobytes(), (UDP_IP, UDP_PORT))
             
            # Preparar datos para enviar
            scale_factor = 5.0 
            data_to_send = smoothed_points_3d.copy()
            data_to_send[:, 1] *= -1 
            data_to_send *= scale_factor

            # --- LA CORRECCIÓN ---
            # Asegurarse de que los datos son float32 (4 bytes por número)
            final_data_bytes = data_to_send.astype(np.float32).tobytes()

            # Enviar los bytes corregidos
            sock.sendto(final_data_bytes, (UDP_IP, UDP_PORT))
                       
    # Visualización 2D (sigue siendo útil)
    mp_drawing.draw_landmarks(frameL, resultsL.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    mp_drawing.draw_landmarks(frameR, resultsR.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    canvas = np.hstack((frameL, frameR))
    cv2.imshow('Motion Capture - Emisor', canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capL.release()
capR.release()
cv2.destroyAllWindows()
pose.close()