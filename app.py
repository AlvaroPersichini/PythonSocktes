import cv2
from ultralytics import YOLO
import threading
import queue

# 1. Clase para leer la cámara en un hilo separado (Máxima fluidez)
class VideoStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.q = queue.Queue(maxsize=3) # Buffer pequeño para tener siempre lo último
        self.stopped = False
        self.t = threading.Thread(target=self.update, args=())
        self.t.daemon = True

    def start(self):
        self.t.start()
        return self

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                continue
            if not self.q.full():
                self.q.put(frame)

    def read(self):
        return self.q.get() if not self.q.empty() else None

# 2. Configuración del modelo más potente (YOLOv8 Nano o Small)
model = YOLO('yolov8n.pt')  # Se descarga solo la primera vez

stream = VideoStream(0).start()
print("SISTEMA ROBUSTO INICIADO...")

while True:
    frame = stream.read()
    if frame is None: continue

    # 3. DETECCIÓN DE ALTA PRECISIÓN
    # persist=True ayuda a mantener el ID de la persona aunque se tape un segundo
    results = model.track(frame, classes=0, conf=0.5, persist=True, verbose=False)

    if results[0].boxes:
        for box in results[0].boxes:
            # Dibujamos un diseño más profesional
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            id_persona = int(box.id) if box.id is not None else 0
            
            # Rectángulo con esquinas redondeadas o estilo 'HUD'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ALERTA ID:{id_persona}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Sistema de Seguridad Robusto v8", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()