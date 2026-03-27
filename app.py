import cv2
import numpy as np

# 1. Cargar el modelo de Red Neuronal
model_file = "res10_300x300_ssd_iter_140000.caffemodel"
config_file = "deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(config_file, model_file)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    h, w = frame.shape[:2]

    # 2. Preparar la imagen para la red neuronal (Blob)
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                  (300, 300), (104.0, 177.0, 123.0))

    # 3. Pasar el blob por la red
    net.setInput(blob)
    detecciones = net.forward()

    # 4. Iterar sobre las detecciones
    for i in range(0, detecciones.shape[2]):
        confianza = detecciones[0, 0, i, 2]

        # Solo mostrar si la confianza es mayor al 50%
        if confianza > 0.5:
            # Obtener coordenadas del cuadro
            box = detecciones[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Dibujar el rectángulo y la confianza
            text = f"{confianza * 100:.2f}%"
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(frame, text, (startX, startY - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

    cv2.imshow("Deteccion con Deep Learning (OpenCV DNN)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()