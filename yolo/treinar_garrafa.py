from ultralytics import YOLO


def main():
    modelo = YOLO(r"D:\projeto\eco-triagem\runs\deteccao_v2\weights\best.pt")

    modelo.train(
        data=r"D:\projeto\eco-triagem\dataset-garrafa\data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        patience=20,
        project=r"D:\projeto\eco-triagem\runs",
        name="garrafa_v1",
    )


if __name__ == "__main__":
    main()