import cv2
import mediapipe as mp
import numpy as np

# --- 1. Inicialización ---

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

cap = cv2.VideoCapture(1)

# --- 2. Bucle Principal ---

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    image = cv2.flip(image, 1)
    
    # Guardar las dimensiones de la imagen para más tarde
    img_h, img_w, img_c = image.shape
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        # Usaremos solo la primera cara detectada
        face_landmarks = results.multi_face_landmarks[0]
        
        # --- 3. ESTIMACIÓN DE POSE 3D ---
        
        # Puntos 2D de la imagen (píxeles) y puntos 3D del modelo de cara genérico
        face_2d = []
        face_3d = []

        # Índices de puntos clave de MediaPipe para solvePnP
        # (Punta de la nariz, mentón, esquina izquierda del ojo, esquina derecha, etc.)
        key_landmarks_indices = [1, 33, 263, 61, 291, 199]

        for idx, lm in enumerate(face_landmarks.landmark):
            if idx in key_landmarks_indices:
                # Obtenemos las coordenadas 2D normalizadas y las desnormalizamos
                x, y = int(lm.x * img_w), int(lm.y * img_h)
                face_2d.append([x, y])

                # Obtenemos las coordenadas 3D (el 'z' es una aproximación)
                # Las multiplicamos por el ancho de la imagen para darles una escala
                face_3d.append([x, y, lm.z * img_w])

        # Convertir a arrays de numpy
        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)

        # Matriz intrínseca de la cámara (una aproximación genérica)
        focal_length = 1 * img_w
        cam_matrix = np.array([[focal_length, 0, img_h / 2],
                               [0, focal_length, img_w / 2],
                               [0, 0, 1]])

        # Coeficientes de distorsión (asumimos que no hay distorsión)
        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        # Resolver la pose usando solvePnP
        success, rot_vec, trans_vec = cv2.solvePnP(
            face_3d, face_2d, cam_matrix, dist_matrix)

        # Proyectar puntos 3D (un cubo en este caso) en la imagen
        # Esto nos mostrará la orientación de la cabeza
        nose_end_point_3d = np.array([[0, 0, 1000.0]], dtype=np.float64)
        nose_end_point_2d, jacobian = cv2.projectPoints(
            nose_end_point_3d, rot_vec, trans_vec, cam_matrix, dist_matrix)
        
        # Dibujar la línea que representa la orientación
        p1 = (int(face_2d[0][0]), int(face_2d[0][1])) # Punta de la nariz
        p2 = (int(nose_end_point_2d[0][0][0]), int(nose_end_point_2d[0][0][1]))
        cv2.line(image, p1, p2, (255, 0, 0), 3)

        # (Opcional) Dibujar la malla de MediaPipe para comparar
        # mp_drawing.draw_landmarks(
        #     image=image,
        #     landmark_list=face_landmarks,
        #     connections=mp_face_mesh.FACEMESH_TESSELATION,
        #     landmark_drawing_spec=None,
        #     connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1))


    cv2.imshow('Pose Facial 3D', image)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()