import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

cap = cv2.VideoCapture(1)

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=1) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("No se pudo leer el frame de la webcam. Saliendo...")
            break

        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # --- NUEVO CÓDIGO AQUÍ ---
        if results.pose_landmarks:
            # Imprimir las coordenadas de un par de landmarks para ver el formato
            # Por ejemplo, la nariz y el hombro izquierdo
            nose = results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            left_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]

            print(f"Nariz (x,y,z): ({nose.x:.2f}, {nose.y:.2f}, {nose.z:.2f})")
            print(f"Hombro Izquierdo (x,y,z): ({left_shoulder.x:.2f}, {left_shoulder.y:.2f}, {left_shoulder.z:.2f})")
            print("-" * 30) # Separador para cada frame

            # Aquí podrías iterar sobre todos los landmarks si quieres verlos todos
            # for id, lm in enumerate(results.pose_landmarks.landmark):
            #     print(f"Landmark {id}: x={lm.x:.2f}, y={lm.y:.2f}, z={lm.z:.2f}, visibility={lm.visibility:.2f}")

            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )
        # --- FIN DEL NUEVO CÓDIGO ---

        cv2.imshow('Mocap Webcam - Presiona Q para salir', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()