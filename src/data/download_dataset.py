
from getpass import getpass
from roboflow import Roboflow

API_KEY = getpass("Roboflow API Key: ")

WORKSPACE = "putri-mawaring-wening-lwwcx"
PROJECT = "traffic-sign-in-indonesia-detection"
VERSION = 3

try:
    rf = Roboflow(api_key=API_KEY)

    project = rf.workspace(WORKSPACE).project(PROJECT)

    dataset = project.version(VERSION).download(
        "yolov8",
        location="data/raw_download_v3"
    )

    print("Download berhasil!")
    print("Lokasi:", dataset.location)

except Exception as e:
    print("Download gagal:", e)
