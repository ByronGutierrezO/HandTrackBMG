# 04_mocap_stabilized.py

import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

# --- Función para redimensionar y recortar sin distorsión ---
def resize_and_crop(image, target_resolution):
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

# --- CARGAR DATOS DE CALIBRACIÓN ---
try:
    calibration = np.load("calibration_data.npz")
    mtxL, distL, mtxR, distR, R, T = [calibration[f] for f in ['mtxL', 'distL', 'mtxR', 'distR', 'R', 'T']]
    w, h = tuple(calibration['image_size'])
    TARGET_RESOLUTION = (w, h)
except FileNotFoundError:
    print("Error: 'calibration_data.npz' no encontrado. Ejecuta la calibración primero.")
    exit()

# --- CONFIGURACIÓN ---
LEFT_CAMERA_PORT = 0
RIGHT_CAMERA_PORT = 1
FLIP_LEFT_CAMERA = False
FLIP_RIGHT_CAMERA = True

# --- NUEVO: Parámetro de suavizado (alpha) ---
# Experimenta con este valor. Rango recomendado: 0.1 a 0.6
# Valor más bajo = más suave, pero más lag.
# Valor más alto = más responsivo, pero más temblor.
SMOOTHING_FACTOR = 0.4

# --- INICIALIZACIÓN ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

P1 = mtxL @ np.hstack((np.eye(3), np.zeros((3, 1))))
P2 = mtxR @ np.hstack((R, T))

capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)

# --- FUNCIÓN DE VISUALIZACIÓN 3D ---
# (Sin cambios)
def plot_3d_skeleton(points_3d):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    connections = mp_pose.POSE_CONNECTIONS
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], c='red', marker='o')
    for connection in connections:
        start_idx, end_idx = connection[0], connection[1]
        ax.plot([points_3d[start_idx, 0], points_3d[end_idx, 0]],
                [points_3d[start_idx, 1], points_3d[end_idx, 1]],
                [points_3d[start_idx, 2], points_3d[end_idx, 2]], 'b')
    ax.set_xlabel('X'), ax.set_ylabel('Y'), ax.set_zlabel('Z')
    center, max_range = points_3d.mean(axis=0), (points_3d.max(axis=0) - points_3d.min(axis=0)).max() / 2.0
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)
    ax.view_init(elev=-90, azim=-90)
    plt.title("Esqueleto 3D Capturado (Estabilizado)")
    plt.show()

# --- BUCLE PRINCIPAL DE CAPTURA Y PROCESAMIENTO ---
last_points_3d = None
# --- NUEVO: Variable para guardar el estado del filtro ---
smoothed_points_3d = None

while True:
    retL, frameL = capL.read()
    retR, frameR = capR.read()
    if not retL or not retR: break
    
    # Pre-procesamiento de frames
    if FLIP_LEFT_CAMERA: frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA: frameR = cv2.flip(frameR, 1)
    frameL, frameR = resize_and_crop(frameL, TARGET_RESOLUTION), resize_and_crop(frameR, TARGET_RESOLUTION)

    # Detección
    resultsL = pose.process(cv2.cvtColor(frameL, cv2.COLOR_BGR2RGB))
    resultsR = pose.process(cv2.cvtColor(frameR, cv2.COLOR_BGR2RGB))
    
    if resultsL.pose_landmarks and resultsR.pose_landmarks:
        # Triangulación (obtenemos los puntos 3D "crudos" y ruidosos)
        landmarksL, landmarksR = resultsL.pose_landmarks.landmark, resultsR.pose_landmarks.landmark
        points_2d_L, points_2d_R = [], []
        for i in range(len(landmarksL)):
            points_2d_L.append([landmarksL[i].x * w, landmarksL[i].y * h])
            points_2d_R.append([landmarksR[i].x * w, landmarksR[i].y * h])
        
        points_2d_L, points_2d_R = np.array(points_2d_L, dtype=np.float32), np.array(points_2d_R, dtype=np.float32)
        points_4d_hom = cv2.triangulatePoints(P1, P2, points_2d_L.T, points_2d_R.T)
        raw_points_3d = (points_4d_hom[:3, :] / points_4d_hom[3, :]).T

        # --- APLICACIÓN DEL FILTRO DE SUAVIZADO ---
        if smoothed_points_3d is None:
            # En el primer frame, inicializamos el filtro con los datos crudos
            smoothed_points_3d = raw_points_3d
        else:
            # Aplicamos la fórmula de suavizado exponencial
            smoothed_points_3d = SMOOTHING_FACTOR * raw_points_3d + (1 - SMOOTHING_FACTOR) * smoothed_points_3d
        
        # Guardamos los puntos suavizados para la visualización final
        last_points_3d = smoothed_points_3d
        
        # Imprimimos las coordenadas suavizadas de la nariz
        nose_3d = smoothed_points_3d[mp_pose.PoseLandmark.NOSE.value]
        print(f"Coordenadas 3D (Nariz Suavizada): X={nose_3d[0]:.2f}, Y={nose_3d[1]:.2f}, Z={nose_3d[2]:.2f}", end='\r')

    # Visualización 2D y combinado de ventana
    mp_drawing.draw_landmarks(frameL, resultsL.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    mp_drawing.draw_landmarks(frameR, resultsR.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    canvas = np.hstack((frameL, frameR))
    cv2.imshow('Motion Capture 3D - Estabilizado', canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- LIMPIEZA Y VISUALIZACIÓN FINAL ---
capL.release()
capR.release()
cv2.destroyAllWindows()
pose.close()

if last_points_3d is not None:
    print("\nMostrando el último esqueleto 3D capturado (estabilizado)...")
    plot_3d_skeleton(last_points_3d)