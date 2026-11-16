from ultralytics import YOLO


def main():
    modelo = YOLO("yolo26n.pt")

    modelo.train(
        data=r"D:\projeto\eco-triagem\dataset-yolo\data.yaml",
        epochs=120,
        imgsz=640,
        batch=16,
        patience=15,
        project=r"D:\projeto\eco-triagem\runs",
        name="deteccao_v2",
    )

    metricas = modelo.val()
    print("mAP50:", metricas.box.map50)
    print("mAP50-95:", metricas.box.map)


if __name__ == "__main__":
    main()