import cv2
import mediapipe as mp
from pythonosc import udp_client

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# --- CONFIGURACIÓN OSC CORREGIDA ---
# ENVIAMOS a 127.0.0.1 porque es la misma PC (localhost)
IP = "127.0.0.1" 
PORT = 5006 
client = udp_client.SimpleUDPClient(IP, PORT)

# --- Variable para controlar el índice de la cámara ---
camera_index = 0
cap = cv2.VideoCapture(camera_index)

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

# Variables de control
show_coordinates = True
recording_animation = False
output_file = None 

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=1) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("No se pudo leer el frame de la webcam. Saliendo...")
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            # --- ENVÍO DE DATOS OSC EN TIEMPO REAL ---
            for landmark_id, landmark in enumerate(results.pose_landmarks.landmark):
                # Usamos el ID del landmark (0-32) en la dirección OSC
                address = f"/mocap/landmark/{landmark_id}"
                
                # Enviamos las coordenadas normalizadas (x, y, z)
                client.send_message(address, [landmark.x, landmark.y, landmark.z])

            # Opcional: Para verificar que se está enviando la data
            # print(f"Enviando datos del landmark 0: {results.pose_landmarks.landmark[0].x:.2f}")

            # --- DIBUJO DE MEDIA PIPE ---
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
        cv2.imshow('Mocap Webcam - Presiona Q para salir', image)

        # Manejo de teclas
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'): 
            break

cap.release()
cv2.destroyAllWindows()