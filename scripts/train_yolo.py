# 1차 학습 (샘플데이터 300장) 
# 훈련:검증 = 8:2로 분리 후 야믈 파일 만들고 학습 시작)

# train_yolo.py
# YOLOv8s & YOLO11n 모델 학습 스크립트

from ultralytics import YOLO

# ==============================
# 1. 데이터 설정
# ==============================

# data.yaml 경로 (프로젝트 루트 기준)
DATA_PATH = "data/data.yaml"


# ==============================
# 2. YOLOv8s 학습 (정확도 모델)
# ==============================

def train_yolov8s():
    print("🚀 YOLOv8s 학습 시작")

    model = YOLO("models/yolov8s.pt")  # 사전학습 모델 로드

    model.train(
        data=DATA_PATH,   # 데이터셋 경로
        epochs=50,        # 학습 횟수 (처음이라 50 추천)
        imgsz=640,        # 이미지 크기
        batch=8,          # 배치 사이즈 (GPU 없으면 4로 낮춰도 됨)
        name="yolov8s_tunnel"  # 결과 폴더 이름
    )

    print("✅ YOLOv8s 학습 완료")


# ==============================
# 3. YOLO11n 학습 (속도+균형 모델)
# ==============================

def train_yolo11n():
    print("🚀 YOLO11n 학습 시작")

    model = YOLO("models/yolo11n.pt")  # 사전학습 모델

    model.train(
        data=DATA_PATH,
        epochs=50,
        imgsz=640,
        batch=8,
        name="yolo11n_tunnel"
    )

    print("✅ YOLO11n 학습 완료")


# ==============================
# 4. 실행
# ==============================

if __name__ == "__main__":
    # 원하는 모델만 실행 가능

    train_yolov8s()
    train_yolo11n()