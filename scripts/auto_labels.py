# 상황별 샘플 프레임을 자동 객체 탐지 및 라벨링_1차

from ultralytics import YOLO
import glob

model = YOLO("models/yolov8n.pt")

# ⭐ 모든 이미지 경로 가져오기
image_paths = glob.glob("../data/sample_frames/**/*.jpg", recursive=True)

model.predict(
    source=image_paths,   # ⭐ 리스트로 넘김
    save=True,
    save_txt=True,
    conf=0.3
)