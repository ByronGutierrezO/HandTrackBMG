# 02_mocap_3d.py (MODIFICADO)

import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

# --- CARGAR DATOS DE CALIBRACIÓN ---
try:
    calibration = np.load("calibration_data.npz")
    mtxL = calibration['mtxL']
    distL = calibration['distL']
    mtxR = calibration['mtxR']
    distR = calibration['distR']
    R = calibration['R']
    T = calibration['T']
    image_size = tuple(calibration['image_size'])
    w, h = image_size
except FileNotFoundError:
    print("Error: Archivo 'calibration_data.npz' no encontrado.")
    print("Por favor, ejecuta primero el script '01_calibrate.py'.")
    exit()

# --- CONFIGURACIÓN ---
LEFT_CAMERA_PORT = 0
RIGHT_CAMERA_PORT = 1

# --- NUEVO: Asegúrate de que estos valores sean los MISMOS que usaste en 01_calibrate.py ---
FLIP_LEFT_CAMERA = False
FLIP_RIGHT_CAMERA = True  # <- Ejemplo: Volteando la cámara derecha

# Inicializar MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# --- CÁLCULO DE MATRICES DE PROYECCIÓN ---
P1 = mtxL @ np.hstack((np.eye(3), np.zeros((3, 1))))
P2 = mtxR @ np.hstack((R, T))

# --- INICIALIZACIÓN DE CÁMARAS ---
capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)

if not capL.isOpened() or not capR.isOpened():
    print("Error: No se pudo abrir una o ambas cámaras.")
    exit()

# --- FUNCIÓN DE VISUALIZACIÓN 3D ---
def plot_3d_skeleton(points_3d):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    connections = mp_pose.POSE_CONNECTIONS
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], c='red', marker='o')
    for connection in connections:
        start_idx = connection[0]
        end_idx = connection[1]
        ax.plot([points_3d[start_idx, 0], points_3d[end_idx, 0]],
                [points_3d[start_idx, 1], points_3d[end_idx, 1]],
                [points_3d[start_idx, 2], points_3d[end_idx, 2]], 'b')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    # Ajustar límites para una mejor visualización
    # Encuentra el centroide del esqueleto
    center = points_3d.mean(axis=0)
    # Establece límites basados en el centroide
    ax.set_xlim([center[0]-1, center[0]+1])
    ax.set_ylim([center[1]-1, center[1]+1])
    ax.set_zlim([center[2]-1, center[2]+1])
    ax.view_init(elev=-90, azim=-90)
    plt.title("Esqueleto 3D Capturado")
    plt.show()

# --- BUCLE PRINCIPAL DE CAPTURA Y PROCESAMIENTO ---
last_points_3d = None
while True:
    retL, frameL = capL.read()
    retR, frameR = capR.read()

    if not retL or not retR:
        print("Fin del stream o error de cámara.")
        break
    
    # --- AÑADIDO: Voltear la imagen si es necesario ---
    if FLIP_LEFT_CAMERA:
        frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA:
        frameR = cv2.flip(frameR, 1)
    # --- FIN DE LA MODIFICACIÓN ---

    # --- PROCESAMIENTO MEDIAPIPE ---
    frameL_rgb = cv2.cvtColor(frameL, cv2.COLOR_BGR2RGB)
    frameR_rgb = cv2.cvtColor(frameR, cv2.COLOR_BGR2RGB)
    resultsL = pose.process(frameL_rgb)
    resultsR = pose.process(frameR_rgb)
    
    # --- TRIANGULACIÓN ---
    if resultsL.pose_landmarks and resultsR.pose_landmarks:
        landmarksL = resultsL.pose_landmarks.landmark
        landmarksR = resultsR.pose_landmarks.landmark
        points_2d_L = []
        points_2d_R = []
        for i in range(len(landmarksL)):
            points_2d_L.append([landmarksL[i].x * w, landmarksL[i].y * h])
            points_2d_R.append([landmarksR[i].x * w, landmarksR[i].y * h])
        points_2d_L = np.array(points_2d_L, dtype=np.float32)
        points_2d_R = np.array(points_2d_R, dtype=np.float32)
        points_4d_hom = cv2.triangulatePoints(P1, P2, points_2d_L.T, points_2d_R.T)
        points_3d = (points_4d_hom[:3, :] / points_4d_hom[3, :]).T
        last_points_3d = points_3d
        nose_3d = points_3d[mp_pose.PoseLandmark.NOSE.value]
        print(f"Coordenadas 3D de la nariz: X={nose_3d[0]:.2f}, Y={nose_3d[1]:.2f}, Z={nose_3d[2]:.2f}", end='\r')

    # --- VISUALIZACIÓN 2D ---
    mp_drawing.draw_landmarks(frameL, resultsL.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    mp_drawing.draw_landmarks(frameR, resultsR.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    cv2.imshow('Cámara Izquierda', frameL)
    cv2.imshow('Cámara Derecha', frameR)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- LIMPIEZA Y VISUALIZACIÓN FINAL ---
capL.release()
capR.release()
cv2.destroyAllWindows()
pose.close()

if last_points_3d is not None:
    print("\nMostrando el último esqueleto 3D capturado...")
    plot_3d_skeleton(last_points_3d)