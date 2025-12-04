# 01_calibrate_auto.py (Versión Final Completa)

import numpy as np
import cv2
import os
import time

# --- Función para redimensionar y recortar sin distorsión ---
def resize_and_crop(image, target_resolution):
    target_w, target_h = target_resolution
    h, w, _ = image.shape
    
    # Calcular aspect ratios
    target_aspect = target_w / target_h
    image_aspect = w / h
    
    if image_aspect > target_aspect:
        # La imagen es más ancha que el destino (ej. 16:9 -> 4:3)
        # Redimensionar basado en la altura
        new_h = target_h
        new_w = int(new_h * image_aspect)
        resized_image = cv2.resize(image, (new_w, new_h))
        # Calcular cuánto recortar de los lados
        crop_x = (new_w - target_w) // 2
        return resized_image[:, crop_x:crop_x + target_w]
    else:
        # La imagen es más alta que el destino (o igual)
        # Redimensionar basado en el ancho
        new_w = target_w
        new_h = int(new_w / image_aspect)
        resized_image = cv2.resize(image, (new_w, new_h))
        # Calcular cuánto recortar de arriba/abajo
        crop_y = (new_h - target_h) // 2
        return resized_image[crop_y:crop_y + target_h, :]

# --- PARÁMETROS DE CONFIGURACIÓN ---
CHECKERBOARD = (9, 6)
LEFT_CAMERA_PORT = 0
RIGHT_CAMERA_PORT = 1
TARGET_RESOLUTION = (640, 480)

FLIP_LEFT_CAMERA = False
FLIP_RIGHT_CAMERA = True

TARGET_CAPTURES = 20
CAPTURE_INTERVAL = 1.0  # Tiempo entre capturas reducido a 1 segundos

IMAGE_DIR = "images"
if not os.path.exists(IMAGE_DIR):
    os.makedirs(IMAGE_DIR)

# --- INICIALIZACIÓN ---
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objpoints, imgpointsL, imgpointsR = [], [], []

capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)
if not capL.isOpened() or not capR.isOpened():
    print("Error: No se pudo abrir una o ambas cámaras.")
    exit()

capture_count, last_capture_time, is_capturing = 0, 0, False
print("Script iniciado. Muestre el tablero para comenzar captura automática.")
print(f"Se tomarán {TARGET_CAPTURES} imágenes, una cada {CAPTURE_INTERVAL} segundos.")

# --- BUCLE PRINCIPAL AUTOMATIZADO ---
while capture_count < TARGET_CAPTURES:
    retL, frameL = capL.read()
    retR, frameR = capR.read()
    if not retL or not retR:
        print("Error al leer frame de la cámara. Saliendo.")
        break

    if FLIP_LEFT_CAMERA: frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA: frameR = cv2.flip(frameR, 1)

    # Aplicar la nueva función de redimensionado y recorte
    frameL = resize_and_crop(frameL, TARGET_RESOLUTION)
    frameR = resize_and_crop(frameR, TARGET_RESOLUTION)
    
    # Crear lienzo y combinar imágenes
    h, w, _ = frameL.shape
    canvas = np.zeros((h + 100, w * 2, 3), dtype=np.uint8)
    canvas[0:h, 0:w] = frameL
    canvas[0:h, w:w*2] = frameR
    
    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)
    retL_corners, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
    retR_corners, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

    current_time = time.time()
    
    if retL_corners and retR_corners:
        if not is_capturing:
            print("Tablero detectado! Iniciando la primera captura en 3 segundos...")
            last_capture_time = current_time + (CAPTURE_INTERVAL - 1.0) # Inicia cuenta regresiva más corta
            is_capturing = True

        if is_capturing and (current_time - last_capture_time >= CAPTURE_INTERVAL):
            last_capture_time = current_time
            capture_count += 1
            objpoints.append(objp)
            imgpointsL.append(cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria))
            imgpointsR.append(cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria))
            cv2.imwrite(os.path.join(IMAGE_DIR, f"left_{capture_count:02d}.png"), frameL)
            cv2.imwrite(os.path.join(IMAGE_DIR, f"right_{capture_count:02d}.png"), frameR)
            print(f"Imagen {capture_count}/{TARGET_CAPTURES} capturada.")

    # --- Mostrar información en pantalla (PARTE RESTAURADA) ---
    text_y_pos = h + 60
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    if not is_capturing:
        msg = "Muestre el tablero a AMBAS camaras para iniciar"
        cv2.putText(canvas, msg, (10, text_y_pos), font, 1, (0, 255, 255), 2)
    else:
        # Contador de capturas
        msg_captures = f"Capturas: {capture_count} / {TARGET_CAPTURES}"
        cv2.putText(canvas, msg_captures, (10, text_y_pos - 20), font, 1.2, (0, 255, 0), 3)
        # Cuenta regresiva
        countdown = max(0, CAPTURE_INTERVAL - (current_time - last_capture_time))
        msg_countdown = f"Siguiente en: {countdown:.1f}s"
        cv2.putText(canvas, msg_countdown, (10, text_y_pos + 30), font, 1.2, (255, 255, 255), 3)
    
    cv2.imshow('Calibracion Automatizada', canvas)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Salida manual.")
        break

# --- PROCESO DE CALIBRACIÓN FINAL ---
print("\nCerrando cámaras... Iniciando calibración...")
capL.release()
capR.release()
cv2.destroyAllWindows()

if not objpoints or len(objpoints) < 5:
    print("No se capturaron suficientes puntos para la calibración. Saliendo.")
    exit()

calib_w, calib_h = TARGET_RESOLUTION

print("Calibrando... Esto puede tardar unos momentos.")
ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpointsL, imgpointsR, None, None, None, None, (calib_w, calib_h), 
    criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
)

if ret:
    print(f"\nCalibracion completada con exito. Error de reproyeccion: {ret}")
    np.savez("calibration_data.npz", 
             mtxL=mtxL, distL=distL, mtxR=mtxR, distR=distR, 
             R=R, T=T, E=E, F=F, image_size=(calib_w, calib_h))
    print("Datos de calibracion guardados en 'calibration_data.npz'")
else:
    print("\nLa calibracion fallo.")