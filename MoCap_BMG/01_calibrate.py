# 01_calibrate.py

import numpy as np
import cv2
import os

# --- PARÁMETROS DE CONFIGURACIÓN ---

# Define el tamaño del tablero de ajedrez (esquinas interiores)
CHECKERBOARD = (9, 6) 

# Asegúrate de que los índices de tus cámaras son correctos.
LEFT_CAMERA_PORT = 0
RIGHT_CAMERA_PORT = 1

# --- NUEVO: Parámetros para voltear la imagen ---
# Cambia a True la cámara que necesites voltear (corregir modo espejo)
FLIP_LEFT_CAMERA = False
FLIP_RIGHT_CAMERA = True  # <- Ejemplo: Volteando la cámara derecha

# Directorio para guardar las imágenes de calibración
IMAGE_DIR = "images"
if not os.path.exists(IMAGE_DIR):
    os.makedirs(IMAGE_DIR)

# --- INICIALIZACIÓN ---
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objpoints = []
imgpointsL = []
imgpointsR = []

capL = cv2.VideoCapture(LEFT_CAMERA_PORT)
capR = cv2.VideoCapture(RIGHT_CAMERA_PORT)

if not capL.isOpened() or not capR.isOpened():
    print("Error: No se pudo abrir una o ambas cámaras.")
    exit()

print("Cámaras abiertas. Presiona 's' para guardar un par de imágenes, 'q' para calibrar.")
img_count = 0

# --- BUCLE DE CAPTURA DE IMÁGENES ---

while True:
    retL, frameL = capL.read()
    retR, frameR = capR.read()

    if not retL or not retR:
        print("Error: No se pudo capturar un frame.")
        break

    # --- AÑADIDO: Voltear la imagen si es necesario ---
    # Se aplica el volteo aquí para que todo lo demás (visualización, detección) use la imagen corregida.
    if FLIP_LEFT_CAMERA:
        frameL = cv2.flip(frameL, 1)
    if FLIP_RIGHT_CAMERA:
        frameR = cv2.flip(frameR, 1)
    # --- FIN DE LA MODIFICACIÓN ---

    # Muestra los videos
    cv2.imshow('Cámara Izquierda', frameL)
    cv2.imshow('Cámara Derecha', frameR)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)

        retL_corners, cornersL = cv2.findChessboardCorners(grayL, CHECKERBOARD, None)
        retR_corners, cornersR = cv2.findChessboardCorners(grayR, CHECKERBOARD, None)

        if retL_corners and retR_corners:
            img_count += 1
            objpoints.append(objp)

            cornersL2 = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
            imgpointsL.append(cornersL2)

            cornersR2 = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
            imgpointsR.append(cornersR2)

            img_nameL = os.path.join(IMAGE_DIR, f"left_{img_count:02d}.png")
            img_nameR = os.path.join(IMAGE_DIR, f"right_{img_count:02d}.png")
            cv2.imwrite(img_nameL, frameL)
            cv2.imwrite(img_nameR, frameR)
            
            print(f"Par de imágenes {img_count} guardado y puntos añadidos.")
        else:
            print("Tablero no detectado en una o ambas cámaras. Inténtalo de nuevo.")

# --- PROCESO DE CALIBRACIÓN --- (Sin cambios a partir de aquí)

print("\nCerrando cámaras... Iniciando calibración...")
capL.release()
capR.release()
cv2.destroyAllWindows()

if not objpoints:
    print("No se capturaron suficientes puntos para la calibración. Saliendo.")
    exit()

h, w = grayL.shape[:2]

print("Calibrando... Esto puede tardar unos momentos.")

ret, mtxL, distL, mtxR, distR, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpointsL, imgpointsR, None, None, None, None, (w, h), 
    criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC
)

if ret:
    print("\nCalibración completada con éxito.")
    np.savez("calibration_data.npz", 
             mtxL=mtxL, distL=distL, 
             mtxR=mtxR, distR=distR, 
             R=R, T=T, E=E, F=F, image_size=(w, h))
    print("Datos de calibración guardados en 'calibration_data.npz'")
else:
    print("\nLa calibración falló.")