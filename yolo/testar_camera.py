from ultralytics import YOLO

modelo = YOLO(r"D:\projeto\eco-triagem\runs\garrafa_v1\weights\best.pt")
modelo.predict(source=0, conf=0.7, show=True)