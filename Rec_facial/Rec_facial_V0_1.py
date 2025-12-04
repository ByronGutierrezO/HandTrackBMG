import cv2
import mediapipe as mp

# --- 1. Inicialización de MediaPipe y OpenCV ---

# Inicializa las soluciones de dibujo y de malla facial de MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Configura las especificaciones para el dibujo de los puntos y las conexiones de la malla
# Puedes cambiar el color (BGR) y el grosor aquí
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))

# Inicializa el detector de malla facial
# - max_num_faces: El número máximo de rostros a detectar.
# - refine_landmarks: Si es True, refina las coordenadas de los labios, ojos y cejas.
# - min_detection_confidence: Umbral de confianza para la detección de rostros.
# - min_tracking_confidence: Umbral de confianza para el seguimiento de rostros.
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Inicializa la captura de video desde la cámara web (el '0' suele ser la cámara por defecto)
cap = cv2.VideoCapture(0)

# --- 2. Bucle Principal de Procesamiento ---

# Bucle para leer fotogramas de la cámara mientras esté abierta
while cap.isOpened():
    # Lee un fotograma de la cámara
    success, image = cap.read()
    if not success:
        print("Ignorando fotograma de cámara vacío.")
        # Si usas un video, podría ser el final. Con una cámara, puede ser un error.
        continue

    # --- 3. Procesamiento de la Imagen ---

    # Para mejorar el rendimiento, marca la imagen como no escribible
    image.flags.writeable = False
    # Convierte la imagen del formato BGR (de OpenCV) a RGB (que usa MediaPipe)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Procesa la imagen RGB con MediaPipe para encontrar la malla facial
    results = face_mesh.process(image_rgb)

    # Vuelve a hacer la imagen escribible para poder dibujar sobre ella
    image.flags.writeable = True

    # Voltea la imagen horizontalmente para una visualización tipo espejo (selfie)
    # y la convierte de nuevo a BGR para mostrarla con OpenCV.
    image = cv2.flip(image, 1)

    # --- 4. Dibujo de la Malla Facial ---

    # Comprueba si se detectaron mallas faciales en el fotograma
    if results.multi_face_landmarks:
        # Itera sobre cada rostro detectado (en nuestro caso, solo uno)
        for face_landmarks in results.multi_face_landmarks:
            # Dibuja la malla sobre el rostro utilizando las utilidades de MediaPipe
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION, # Dibuja las líneas de la malla
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec)

    # --- 5. Mostrar el Resultado ---

    # Muestra la imagen con la malla facial en una ventana llamada 'Malla Facial con MediaPipe'
    cv2.imshow('Malla Facial con MediaPipe', image)

    # Si se presiona la tecla ESC (código 27), se rompe el bucle
    if cv2.waitKey(5) & 0xFF == 27:
        break

# --- 6. Liberación de Recursos ---

# Libera el objeto de captura de video
cap.release()
# Cierra todas las ventanas de OpenCV
cv2.destroyAllWindows()