import os

from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()

rf = Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))
projeto = rf.workspace("leticia-lima").project("platic-bottle-test")
dataset = projeto.version(1).download(
    "yolov8",
    location=r"D:\projeto\eco-triagem\dataset-garrafa",
)
print(dataset.location)