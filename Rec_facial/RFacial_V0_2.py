import cv2
import mediapipe as mp

# --- 1. Inicialización de MediaPipe y OpenCV ---

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))

# Inicializa el detector de malla facial
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Inicializa la captura de video desde la cámara web
cap = cv2.VideoCapture(0)

# --- 2. Bucle Principal de Procesamiento ---

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignorando fotograma de cámara vacío.")
        continue

    # --- 3. Corrección del Efecto Espejo ---

    # CORRECCIÓN 1: Voltear la imagen horizontalmente ANTES de procesarla.
    # Esto crea una vista tipo "selfie" y asegura que la malla se mueva
    # en la misma dirección que tu cabeza.
    image = cv2.flip(image, 1)

    # Para mejorar el rendimiento, marca la imagen como no escribible.
    # Esto pasa la imagen por referencia, lo que es más eficiente.
    image.flags.writeable = False
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Procesa la imagen ya volteada para encontrar la malla facial
    results = face_mesh.process(image_rgb)

    # Vuelve a hacer la imagen escribible para poder dibujar sobre ella.
    image.flags.writeable = True

    # --- 4. Dibujo de la Malla Facial ---

    # EXPLICACIÓN 2: ¿Cómo la malla permanece sobre el rostro?
    # Este bloque de código se ejecuta para cada fotograma del video.
    # Mientras MediaPipe detecte un rostro (results.multi_face_landmarks no esté vacío),
    # volverá a dibujar la malla en la posición actualizada de tu cara.
    # Por eso, la malla sigue tus movimientos en tiempo real.
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec)

    # --- 5. Mostrar el Resultado y Salir ---

    # Muestra la imagen resultante en una ventana
    cv2.imshow('Malla Facial Corregida', image)

    # CORRECCIÓN 3: Salir del programa al presionar la tecla 'q'.
    # cv2.waitKey(5) espera 5 milisegundos por una tecla.
    # ord('q') obtiene el código de la tecla 'q'.
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# --- 6. Liberación de Recursos ---

cap.release()
cv2.destroyAllWindows()