import cv2
import mediapipe as mp
from pythonosc import udp_client

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# --- CONFIGURACIÓN DE CONEXIÓN ---
# Enviamos al localhost (127.0.0.1)
IP = "127.0.0.1" 
PORT = 5006 
client = udp_client.SimpleUDPClient(IP, PORT)

# ID del Landmark de la Nariz
NOSE_ID = 0

# Configuración de cámara
cap = cv2.VideoCapture(0)
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=1) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            # Obtener el punto de la Nariz
            nose_landmark = results.pose_landmarks.landmark[NOSE_ID]
            
            # --- ENVÍO OSC ---
            address = f"/mocap/landmark/{NOSE_ID}"
            client.send_message(address, [nose_landmark.x, nose_landmark.y, nose_landmark.z])
            
            # DEBUG: Imprimir la data enviada (verifica en tu consola de VS Code)
            print(f"Nariz enviada: X={nose_landmark.x:.2f}, Y={nose_landmark.y:.2f}")

            # DIBUJO
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
        cv2.imshow('Mocap Nariz - Presiona Q para salir', image)

        if cv2.waitKey(10) & 0xFF == ord('q'): 
            break

cap.release()
cv2.destroyAllWindows()