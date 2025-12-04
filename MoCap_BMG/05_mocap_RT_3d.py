# 05_mocap_realtime_3d_FINAL_V4.py

import cv2
import numpy as np
import mediapipe as mp
import open3d as o3d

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
SMOOTHING_FACTOR = 0.3

# --- INICIALIZACIÓN ---
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
P1 = mtxL @ np.hstack((np.eye(3), np.zeros((3, 1))))
P2 = mtxR @ np.hstack((R, T))
capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)

# --- INICIALIZACIÓN DE OPEN3D ---
vis = o3d.visualization.Visualizer()
vis.create_window(window_name="Visualizador 3D en Tiempo Real")

num_landmarks = 33
points_3d_o3d = o3d.geometry.PointCloud()
points_3d_o3d.points = o3d.utility.Vector3dVector(np.zeros((num_landmarks, 3)))
# --- MEJORA VISUAL: Pintar los puntos de rojo ---
points_3d_o3d.paint_uniform_color([1.0, 0.0, 0.0]) # Rojo

lineset = o3d.geometry.LineSet()
connections = list(mp_pose.POSE_CONNECTIONS)
lineset.points = points_3d_o3d.points
lineset.lines = o3d.utility.Vector2iVector(connections)
lineset.colors = o3d.utility.Vector3dVector([[0, 0, 1] for _ in range(len(connections))]) # Huesos en azul

vis.add_geometry(points_3d_o3d)
vis.add_geometry(lineset)

# --- BUCLE PRINCIPAL ---
smoothed_points_3d = None
is_running = True
is_view_initialized = False

while is_running:
    retL, frameL = capL.read()
    retR, frameR = capR.read()
    if not retL or not retR: break
    
    # Pre-procesamiento
    if FLIP_LEFT_CAMERA: frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA: frameR = cv2.flip(frameR, 1)
    frameL, frameR = resize_and_crop(frameL, TARGET_RESOLUTION), resize_and_crop(frameR, TARGET_RESOLUTION)

    # Detección
    resultsL = pose.process(cv2.cvtColor(frameL, cv2.COLOR_BGR2RGB))
    resultsR = pose.process(cv2.cvtColor(frameR, cv2.COLOR_BGR2RGB))
    
    if resultsL.pose_landmarks and resultsR.pose_landmarks:
        # Triangulación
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
            
            smoothed_points_3d[:, 1] *= -1 
            
            # --- LA CORRECCIÓN CLAVE ---
            # Crear el vector de puntos una sola vez
            new_points_vector = o3d.utility.Vector3dVector(smoothed_points_3d)
            # Actualizar AMBOS, los puntos y los extremos de las líneas
            points_3d_o3d.points = new_points_vector
            lineset.points = new_points_vector # <--- ¡ESTA LÍNEA FALTABA!
            
            vis.update_geometry(points_3d_o3d)
            vis.update_geometry(lineset)
            
            if not is_view_initialized:
                vis.reset_view_point(True)
                is_view_initialized = True
                print("Vista 3D inicializada.")

    is_running = vis.poll_events()
    vis.update_renderer()

    # Visualización 2D
    mp_drawing.draw_landmarks(frameL, resultsL.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    mp_drawing.draw_landmarks(frameR, resultsR.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    canvas = np.hstack((frameL, frameR))
    cv2.imshow('Motion Capture 3D - Vista 2D', canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- LIMPIEZA FINAL ---
capL.release()
capR.release()
cv2.destroyAllWindows()
vis.destroy_window()
pose.close()