import cv2
import os
import time
from ultralytics import YOLO
from datetime import datetime

# ==============================
# 🔥 0. 설정
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

VIDEO_PATH = os.path.join(BASE_DIR, "data/raw_video/test_tunnel_사패산.mp4")
MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolov8s_tunnel/weights/best.pt")

CONF = 0.25
IOU = 0.5

# ==============================
# 🔥 1. 출력 설정
# ==============================

now = datetime.now().strftime("%Y%m%d_%H%M")
model_name = f"yolov8s_test_{now}"

VIDEO_OUTPUT_PATH = f"outputs/videos/{model_name}.mp4"
LOG_OUTPUT_PATH = f"outputs/logs/{model_name}.txt"

os.makedirs("outputs/videos", exist_ok=True)
os.makedirs("outputs/logs", exist_ok=True)

# ==============================
# 🔥 2. 모델 로드
# ==============================

model = YOLO(MODEL_PATH)

# ==============================
# 🔥 3. 영상 로드
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps, (width, height))

# ==============================
# 🔥 4. 로그 변수
# ==============================

frame_logs = []   # 프레임별 기록
frame_count = 0

start_time = time.time()

print("🚀 모델 테스트 시작")

# ==============================
# 🔥 5. 영상 처리
# ==============================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 밝기 보정
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    # 추론 시작 시간
    t1 = time.time()

    results = model(frame, conf=CONF, iou=IOU, verbose=False)

    t2 = time.time()
    inference_time = t2 - t1

    detections = 0
    confidences = []

    # ==============================
    # 🔥 결과 처리
    # ==============================

    for box in results[0].boxes:
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections += 1
        confidences.append(conf)

        # 박스 그리기
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # ==============================
    # 🔥 프레임 로그 저장
    # ==============================

    frame_logs.append({
        "frame": frame_count,
        "detections": detections,
        "avg_conf": sum(confidences)/len(confidences) if confidences else 0,
        "max_conf": max(confidences) if confidences else 0,
        "min_conf": min(confidences) if confidences else 0,
        "inference_time": inference_time
    })

    frame_count += 1

    # 화면 출력
    cv2.imshow("Detection", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 🔥 6. 전체 통계
# ==============================

end_time = time.time()
total_time = end_time - start_time

fps_total = frame_count / total_time

all_detections = [f["detections"] for f in frame_logs]
all_conf = [f["avg_conf"] for f in frame_logs]

# ==============================
# 🔥 7. 로그 저장
# ==============================

with open(LOG_OUTPUT_PATH, "w") as f:

    f.write("===== 전체 성능 =====\n")
    f.write(f"Total Frames: {frame_count}\n")
    f.write(f"FPS: {fps_total:.2f}\n")
    f.write(f"Avg Detection: {sum(all_detections)/len(all_detections):.2f}\n")
    f.write(f"Max Detection: {max(all_detections)}\n")
    f.write(f"Min Detection: {min(all_detections)}\n\n")

    f.write("===== 프레임별 로그 =====\n")

    for log in frame_logs:
        f.write(
            f"Frame {log['frame']} | "
            f"Detections: {log['detections']} | "
            f"Conf(avg/max/min): {log['avg_conf']:.2f}/{log['max_conf']:.2f}/{log['min_conf']:.2f} | "
            f"InferTime: {log['inference_time']:.4f}\n"
        )

print("📊 로그 저장 완료")
print("🎬 영상 저장 완료")

cap.release()
out.release()
cv2.destroyAllWindows()