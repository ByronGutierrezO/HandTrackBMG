# 03_test_triangulation.py (CORREGIDO CON CROP)

import cv2
import numpy as np
import mediapipe as mp

# --- NUEVO: Función para redimensionar y recortar sin distorsión ---
def resize_and_crop(image, target_resolution):
    target_w, target_h = target_resolution
    h, w, _ = image.shape
    
    # Calcular aspect ratios
    target_aspect = target_w / target_h
    image_aspect = w / h
    
    if image_aspect > target_aspect:
        # La imagen es más ancha que el destino (ej. 16:9 -> 4:3)
        # Redimensionar basado en la altura
        new_h = target_h
        new_w = int(new_h * image_aspect)
        resized_image = cv2.resize(image, (new_w, new_h))
        # Calcular cuánto recortar de los lados
        crop_x = (new_w - target_w) // 2
        return resized_image[:, crop_x:crop_x + target_w]
    else:
        # La imagen es más alta que el destino (o igual)
        # Redimensionar basado en el ancho
        new_w = target_w
        new_h = int(new_w / image_aspect)
        resized_image = cv2.resize(image, (new_w, new_h))
        # Calcular cuánto recortar de arriba/abajo
        crop_y = (new_h - target_h) // 2
        return resized_image[crop_y:crop_y + target_h, :]

# --- CARGAR DATOS DE CALIBRACIÓN ---
try:
    calibration = np.load("calibration_data.npz")
    mtxL, distL = calibration['mtxL'], calibration['distL']
    mtxR, distR = calibration['mtxR'], calibration['distR']
    R, T = calibration['R'], calibration['T']
    w, h = tuple(calibration['image_size'])
    TARGET_RESOLUTION = (w, h)
except FileNotFoundError:
    print("Error: 'calibration_data.npz' no encontrado.")
    exit()

# --- CONFIGURACIÓN ---
LEFT_CAMERA_PORT = 0
RIGHT_CAMERA_PORT = 1
FLIP_LEFT_CAMERA = False
FLIP_RIGHT_CAMERA = True
CONFIDENCE_THRESHOLD = 0.8

# --- INICIALIZACIÓN ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.7)
P1 = mtxL @ np.hstack((np.eye(3), np.zeros((3, 1))))
P2 = mtxR @ np.hstack((R, T))
capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)

print("Iniciando prueba de triangulación (con corrección de aspect ratio).")
print("Presiona 'q' para salir.")

# --- BUCLE DE PRUEBA ---
while True:
    retL, frameL = capL.read()
    retR, frameR = capR.read()
    if not retL or not retR: break

    if FLIP_LEFT_CAMERA: frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA: frameR = cv2.flip(frameR, 1)

    # --- APLICAR LA NUEVA FUNCIÓN ---
    frameL = resize_and_crop(frameL, TARGET_RESOLUTION)
    frameR = resize_and_crop(frameR, TARGET_RESOLUTION)
    
    resultsL = pose.process(cv2.cvtColor(frameL, cv2.COLOR_BGR2RGB))
    resultsR = pose.process(cv2.cvtColor(frameR, cv2.COLOR_BGR2RGB))

    if resultsL.pose_landmarks and resultsR.pose_landmarks:
        landmarkL_nose = resultsL.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE.value]
        landmarkR_nose = resultsR.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE.value]

        if landmarkL_nose.visibility > CONFIDENCE_THRESHOLD and landmarkR_nose.visibility > CONFIDENCE_THRESHOLD:
            point_2d_L = np.array([[landmarkL_nose.x * w, landmarkL_nose.y * h]], dtype=np.float32)
            point_2d_R = np.array([[landmarkR_nose.x * w, landmarkR_nose.y * h]], dtype=np.float32)

            point_4d_hom = cv2.triangulatePoints(P1, P2, point_2d_L.T, point_2d_R.T)
            point_3d = (point_4d_hom[:3] / point_4d_hom[3]).T[0]

            print(f"Coordenadas 3D de la NARIZ: X={point_3d[0]:.3f}, Y={point_3d[1]:.3f}, Z={point_3d[2]:.3f}", end='\r')

            cv2.circle(frameL, (int(point_2d_L[0,0]), int(point_2d_L[0,1])), 5, (0, 255, 0), -1)
            cv2.circle(frameR, (int(point_2d_R[0,0]), int(point_2d_R[0,1])), 5, (0, 255, 0), -1)
            
    combined_frame = np.hstack((frameL, frameR))
    cv2.imshow('Prueba de Triangulación - Izquierda | Derecha', combined_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capL.release()
capR.release()
cv2.destroyAllWindows()
pose.close()