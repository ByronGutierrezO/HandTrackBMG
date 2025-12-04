import cv2
import mediapipe as mp
from pythonosc import udp_client
import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# --- CONFIGURACIÓN OSC ---
# Dirección IP de tu propia máquina (si Blender está en la misma PC)
# Si están en PCs diferentes, usa la IP de la máquina de Blender.
IP = "127.0.0.1" 
PORT = 5006 # Un puerto común para OSC. ¡Asegúrate de que no esté en uso!

client = udp_client.SimpleUDPClient(IP, PORT)

# --- Variable para controlar el índice de la cámara ---
camera_index = 0

cap = cv2.VideoCapture(camera_index)

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# --- Variables de control para las nuevas funcionalidades (inicialmente desactivadas) ---
show_coordinates = True
recording_animation = False
output_file = None # Para guardar las coordenadas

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

        coords_left_column = []
        coords_right_column = []

        if results.pose_landmarks:
            # --- DICCIONARIO CORREGIDO: la llave de cierre estaba faltando ---
            landmarks_to_track = {
                "Nariz": mp_pose.PoseLandmark.NOSE,
                "Ojo Izq.": mp_pose.PoseLandmark.LEFT_EYE, # Añadido para la cabeza
                "Ojo Der.": mp_pose.PoseLandmark.RIGHT_EYE,
                "Oreja Izq.": mp_pose.PoseLandmark.LEFT_EAR,
                "Oreja Der.": mp_pose.PoseLandmark.RIGHT_EAR,
                "Hombro Izq.": mp_pose.PoseLandmark.LEFT_SHOULDER,
                "Hombro Der.": mp_pose.PoseLandmark.RIGHT_SHOULDER,
                "Codo Izq.": mp_pose.PoseLandmark.LEFT_ELBOW,
                "Codo Der.": mp_pose.PoseLandmark.RIGHT_ELBOW,
                "Mano Izq.": mp_pose.PoseLandmark.LEFT_WRIST,
                "Mano Der.": mp_pose.PoseLandmark.RIGHT_WRIST,
                "Cadera Izq.": mp_pose.PoseLandmark.LEFT_HIP,
                "Cadera Der.": mp_pose.PoseLandmark.RIGHT_HIP,
                "Rodilla Izq.": mp_pose.PoseLandmark.LEFT_KNEE,
                "Rodilla Der.": mp_pose.PoseLandmark.RIGHT_KNEE,
                "Tobillo Izq.": mp_pose.PoseLandmark.LEFT_ANKLE,
                "Tobillo Der.": mp_pose.PoseLandmark.RIGHT_ANKLE,
                "Talon Izq.": mp_pose.PoseLandmark.LEFT_HEEL,
                "Talon Der.": mp_pose.PoseLandmark.RIGHT_HEEL,
                "Pie Izq.": mp_pose.PoseLandmark.LEFT_FOOT_INDEX,
                "Pie Der.": mp_pose.PoseLandmark.RIGHT_FOOT_INDEX
            } # <-- AQUI ESTABA FALTANDO LA LLAVE DE CIERRE
            # --- ENVÍO DE DATOS OSC EN TIEMPO REAL ---
            # 2. Iterar sobre todos los puntos clave
            for landmark_id, landmark in enumerate(results.pose_landmarks.landmark):
                # Crear la dirección OSC. Usaremos el índice del landmark (0 al 32)
                # para enviar sus coordenadas.
                address = f"/mocap/landmark/{landmark_id}"
                
                # Enviar el mensaje con las coordenadas (x, y, z)
                # Las coordenadas de MediaPipe (x, y, z) están normalizadas (0 a 1)
                client.send_message(address, [landmark.x, landmark.y, landmark.z])
                #1 DIAGNÓSTICO: CONFIRMAR ENVÍO
            print(f"Enviando datos al frame: {cv2.getTickCount()}")

            # --- Si estamos grabando, guardar las coordenadas en un archivo ---
            if recording_animation and output_file:
                # Escribir un encabezado si es la primera línea
                if output_file.tell() == 0:
                    header = "frame," + ",".join([f"{name}_x,{name}_y,{name}_z" for name in landmarks_to_track.keys()]) + "\n"
                    output_file.write(header)
                
                # Escribir los datos del frame actual
                frame_data = [str(cap.get(cv2.CAP_PROP_POS_FRAMES))] # Número de frame
                for name, landmark_id in landmarks_to_track.items():
                    lm = results.pose_landmarks.landmark[landmark_id]
                    frame_data.extend([f"{lm.x:.4f}", f"{lm.y:.4f}", f"{lm.z:.4f}"])
                output_file.write(",".join(frame_data) + "\n")


            for name, landmark_id in landmarks_to_track.items():
                lm = results.pose_landmarks.landmark[landmark_id]
                coord_text = f"{name}: x={lm.x:.2f}, y={lm.y:.2f}, z={lm.z:.2f}"
                
                if "Der." in name:
                    coords_right_column.append(coord_text)
                else: # Incluye Nariz, Ojo Izq, Oreja Izq, Hombro Izq, etc.
                    coords_left_column.append(coord_text)


            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )
        
        # --- Dibujar un fondo semitransparente para el texto si show_coordinates es True ---
        if show_coordinates:
            max_lines = max(len(coords_left_column), len(coords_right_column))
            text_area_height = (max_lines * 20) + 30 
            
            overlay = image.copy()
            cv2.rectangle(overlay, (0, image.shape[0] - text_area_height), 
                          (image.shape[1], image.shape[0]), (0, 0, 0), -1) 
            alpha = 0.6 
            image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)


            font_scale = 0.5
            font_thickness = 1
            line_height = 20 
            text_color = (255, 255, 255) 

            start_y_left = image.shape[0] - text_area_height + 20
            for i, coord_text in enumerate(coords_left_column):
                cv2.putText(image, 
                            coord_text, 
                            (10, start_y_left + (i * line_height)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            font_scale, 
                            text_color, 
                            font_thickness, 
                            cv2.LINE_AA)

            start_y_right = image.shape[0] - text_area_height + 20
            x_pos_right_column = image.shape[1] // 2 + 50 
            for i, coord_text in enumerate(coords_right_column):
                cv2.putText(image, 
                            coord_text, 
                            (x_pos_right_column, start_y_right + (i * line_height)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            font_scale, 
                            text_color, 
                            font_thickness, 
                            cv2.LINE_AA)

        # --- Mostrar estado de grabación ---
        if recording_animation:
            cv2.putText(image, 
                        "GRABANDO...", 
                        (DISPLAY_WIDTH - 200, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, 
                        (0, 0, 255), # Rojo
                        2, 
                        cv2.LINE_AA)


        cv2.imshow('Mocap Webcam - Presiona Q para salir', image)

        # --- Manejo de teclas para las nuevas funcionalidades ---
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            show_coordinates = not show_coordinates
        elif key == ord('s'):
            screenshot_name = f"captura_{cv2.getTickCount()}.png"
            cv2.imwrite(screenshot_name, image)
            print(f"Captura guardada: {screenshot_name}")
        elif key == ord('r'):
            recording_animation = not recording_animation
            if recording_animation:
                animation_filename = f"mocap_animation_{cv2.getTickCount()}.csv"
                output_file = open(animation_filename, 'w')
                print(f"Iniciando grabación en: {animation_filename}")
            else:
                if output_file:
                    output_file.close()
                    output_file = None
                    print("Grabación detenida.")
        
        # --- NUEVA FUNCIONALIDAD: Cambiar de cámara al presionar '0', '1', o '2' ---
        elif key == ord('0'):
            if camera_index != 0:
                cap.release()
                camera_index = 0
                cap = cv2.VideoCapture(camera_index)
                print("Cambiando a la cámara 0...")
        elif key == ord('1'):
            if camera_index != 1:
                cap.release()
                camera_index = 1
                cap = cv2.VideoCapture(camera_index)
                print("Cambiando a la cámara 1...")
        elif key == ord('2'):
            if camera_index != 2:
                cap.release()
                camera_index = 2
                cap = cv2.VideoCapture(camera_index)
                print("Cambiando a la cámara 2...")

cap.release()
if output_file:
    output_file.close()
cv2.destroyAllWindows()