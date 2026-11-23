from ultralytics import YOLO

modelo = YOLO(r"D:\projeto\eco-triagem\runs\garrafa_v2\weights\best.pt")
modelo.predict(source=0, conf=0.5, show=True)