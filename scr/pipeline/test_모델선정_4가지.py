# Yolo 모델 4가지 테스트로 모델 선정 
# FPS(속도), 탐지 수, 정확 도 로 판단  >>> yolo11n 객체탐지 + yolo8s로 정확도 검증으로 결정



import cv2
import os
import time
from ultralytics import YOLO

# ==============================
# 🔥 0. 설정 (여기만 바꾸면 됨)
# ==============================

# VIDEO_PATH = "D:/파이널프로젝트/smart_turnnel_v1/data/raw_video/tunnel_서울_1.mp4"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
VIDEO_PATH = os.path.join(BASE_DIR, "data/raw_video/tunnel_서울_1.mp4")

# MODEL_PATH = "models/yolov8s.pt"
# MODEL_PATH = "models/yolov8n.pt"
# MODEL_PATH = "models/yolov8m.pt"

MODEL_PATH = os.path.join(BASE_DIR, "models/yolo11n.pt")

CONF = 0.25
IOU = 0.5

# 차량 클래스 (COCO 기준)
VEHICLE_CLASSES = [2, 3, 5, 7]

# ==============================
# 🔥 1. 모델 이름 추출
# ==============================
model_name = os.path.splitext(os.path.basename(MODEL_PATH))[0]

# ==============================
# 🔥 2. 출력 폴더 생성
# ==============================
VIDEO_OUTPUT_DIR = "outputs/videos"
LOG_OUTPUT_DIR = "outputs/logs"

os.makedirs(VIDEO_OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_OUTPUT_DIR, exist_ok=True)

VIDEO_OUTPUT_PATH = f"{VIDEO_OUTPUT_DIR}/{model_name}_result.mp4"
LOG_OUTPUT_PATH = f"{LOG_OUTPUT_DIR}/{model_name}_log.txt"

# ==============================
# 🔥 3. 모델 로드
# ==============================
model = YOLO(MODEL_PATH)

# ==============================
# 🔥 4. 영상 로드
# ==============================
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ==============================
# 🔥 5. 영상 저장 설정
# ==============================
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps, (width, height))

# ==============================
# 🔥 6. 로그 변수 초기화
# ==============================
frame_count = 0
total_detections = 0
total_conf = 0

start_time = time.time()

print(f"🚀 {model_name} 실행 시작")

# ==============================
# 🔥 7. 영상 처리 루프
# ==============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("⚠️ 영상 종료")
        break

    # ==============================
    # 🔥 전처리 (터널 밝기 보정)
    # ==============================
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    # ==============================
    # 🔥 YOLO 탐지
    # ==============================
    results = model(frame, conf=CONF, iou=IOU, verbose=False)

    detections_in_frame = 0

    # ==============================
    # 🔥 탐지 결과 처리
    # ==============================
    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        # 차량만 필터링
        if cls not in VEHICLE_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # 탐지 수 + confidence 누적
        detections_in_frame += 1
        total_conf += conf

        # ==============================
        # 🔥 박스 그리기
        # ==============================
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"{model_name} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # ==============================
    # 🔥 로그 누적
    # ==============================
    total_detections += detections_in_frame
    frame_count += 1

    # ==============================
    # 🔥 화면 출력
    # ==============================
    cv2.imshow("Detection", frame)

    # ==============================
    # 🔥 영상 저장
    # ==============================
    out.write(frame)

    # 종료 키
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 종료")
        break

# ==============================
# 🔥 8. 로그 계산
# ==============================
end_time = time.time()
elapsed_time = end_time - start_time

fps_result = frame_count / elapsed_time if elapsed_time > 0 else 0
avg_detection = total_detections / frame_count if frame_count else 0
avg_conf = total_conf / total_detections if total_detections else 0

# ==============================
# 🔥 9. 로그 저장
# ==============================
with open(LOG_OUTPUT_PATH, "w") as f:
    f.write(f"Model: {model_name}\n")
    f.write(f"FPS: {fps_result:.2f}\n")
    f.write(f"Avg Detections: {avg_detection:.2f}\n")
    f.write(f"Avg Confidence: {avg_conf:.2f}\n")

print(f"📊 로그 저장 완료: {LOG_OUTPUT_PATH}")
print(f"🎬 영상 저장 완료: {VIDEO_OUTPUT_PATH}")

# ==============================
# 🔥 10. 종료 처리
# ==============================
cap.release()
out.release()
cv2.destroyAllWindows()