import time
from pathlib import Path

import cv2
from ultralytics import YOLO

SAIDA = Path(r"D:\projeto\eco-triagem\negativas-dificeis")
SAIDA.mkdir(parents=True, exist_ok=True)

modelo = YOLO(r"D:\projeto\eco-triagem\runs\garrafa_v2\weights\best.pt")
camera = cv2.VideoCapture(0)

salvos = 0
ultimo = 0.0

while True:
    ok, frame = camera.read()
    if not ok:
        break

    resultado = modelo.predict(frame, conf=0.3, verbose=False)[0]
    agora = time.time()

    if len(resultado.boxes) and agora - ultimo > 0.7:
        cv2.imwrite(str(SAIDA / f"fp_{int(agora * 1000)}.jpg"), frame)
        salvos += 1
        ultimo = agora

    cv2.imshow("coletando - Q para sair", resultado.plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print(f"{salvos} frames salvos em {SAIDA}")