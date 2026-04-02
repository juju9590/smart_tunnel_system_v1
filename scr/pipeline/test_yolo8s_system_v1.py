# YOLOv8s + ByteTrack 기반 속도 측정 시스템 테스트 (차량ID추적 + 속도 계산 + 정체/사고 판단)
# - 모델: YOLOv8s (터널 특화) 
# - 영상: 터널 내 차량 흐름 (성산방면 양평교)   



import cv2
import os
import time
from ultralytics import YOLO
from datetime import datetime

# ==============================
# 🔥 0. 기본 설정
# ==============================

# 프로젝트 루트 경로 (scr 기준 → 상위 폴더)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
# 테스트 영상 경로
VIDEO_PATH = os.path.join(BASE_DIR, "data/raw_video/test_tunnel_성산방면(양평교).mp4")
# 학습된 YOLOv8s 모델 경로
MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolov8s_tunnel/weights/best.pt")

# 탐지 설정
CONF = 0.25 # confidence threshold (신뢰도)
IOU = 0.5 # IoU threshold

# ==============================
# 🔥 1. 출력 설정
# ==============================

# 시간 기반 파일명 (로그 관리용)
now = datetime.now().strftime("%Y%m%d_%H%M")
model_name = f"yolov8s_speed_{now}"

VIDEO_OUTPUT_PATH = f"outputs/videos/{model_name}.mp4"
LOG_OUTPUT_PATH = f"outputs/logs/{model_name}.txt"

# 출력 폴더 생성
os.makedirs("outputs/videos", exist_ok=True)
os.makedirs("outputs/logs", exist_ok=True)

# ==============================
# 🔥 2. 모델 로드
# ==============================

# YOLO 모델 불러오기
model = YOLO(MODEL_PATH)

# ==============================
# 🔥 3. 영상 로드
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

# 영상 정보 가져오기
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 영상 저장 설정
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps, (width, height))

# ==============================
# 🔥 4. 변수 초기화
# ==============================

frame_logs = [] # 프레임별 로그 저장
frame_count = 0 # 프레임 수

track_data = {}  # 🔥 ID별 좌표 저장(추적용)

start_time = time.time()

print("🚀 속도 기반 시스템 시작")

# ==============================
# 🔥 5. 영상 처리 루프
# ==============================

while True:
    ret, frame = cap.read()

    if not ret:
        print("⚠️ 영상 종료")
        break

    # -----------------------------
    # 전처리 (터널 밝기 보정)
    # -----------------------------
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    # -----------------------------
    # YOLO + ByteTrack (추론 시간 측정 시작)
    # -----------------------------
    t1 = time.time()

    # YOLO + ByteTrack (핵심)
    results = model.track(
        frame,
        conf=CONF,
        iou=IOU,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    t2 = time.time()
    inference_time = t2 - t1

    speeds = []          # 🔥 프레임 내 속도 리스트
    stopped_count = 0    # 정지 차량 수

    # ==============================
    # 🔥 탐지 + 속도 계산
    # ==============================

    for box in results[0].boxes:

        if box.id is None:
            continue

        track_id = int(box.id[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # 중심 좌표
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # -----------------------------
        # 🔥 ID별 위치 저장
        # -----------------------------
        if track_id not in track_data:
            track_data[track_id] = []

        track_data[track_id].append((cx, cy))

        # 최근 2개 좌표만 유지 (속도 계산용)
        if len(track_data[track_id]) > 2:
            track_data[track_id].pop(0)

        # -----------------------------
        # 🔥 속도 계산
        # -----------------------------
        speed = 0

        if len(track_data[track_id]) == 2:
            p1, p2 = track_data[track_id]

            # 픽셀 이동 거리 = 속도
            speed = ((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2) ** 0.5
            speeds.append(speed)

        # -----------------------------
        # 🔥 정지 차량 판단
        # -----------------------------
        if speed < 2: # 임계값 (튜닝 가능)
            stopped_count += 1

        # -----------------------------
        # 🔥 시각화 (박스 + ID 표시)
        # -----------------------------
        label = f"ID:{track_id} S:{speed:.1f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # ==============================
    # 🔥 평균 속도 계산
    # ==============================

    avg_speed = sum(speeds) / len(speeds) if speeds else 0

    # ==============================
    # 🔥 상태 판단 (속도 기반 핵심🔥)
    # ==============================

    state = "NORMAL"
    risk = "LOW"

    if avg_speed < 2:
        state = "JAM"
        risk = "HIGH"

    elif avg_speed < 5:
        state = "CONGESTION"
        risk = "MEDIUM"

    # 사고 의심
    if stopped_count >= 2:
        state = "ACCIDENT SUSPECTED"
        risk = "CRITICAL"

    # ==============================
    # 화면 정보 출력
    # ==============================

    cv2.putText(frame, f"Avg Speed: {avg_speed:.2f}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Stopped: {stopped_count}", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"State: {state}", (10,90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"Risk: {risk}", (10,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    # ==============================
    # 🔥 로그 저장
    # ==============================

    frame_logs.append({
        "frame": frame_count,
        "avg_speed": avg_speed,
        "stopped": stopped_count,
        "state": state,
        "risk": risk,
        "inference_time": inference_time
    })

    frame_count += 1

    # 화면 출력 + 저장
    cv2.imshow("Speed System", frame)
    out.write(frame)

    # 종료 조건 (q 키)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 🔥 6. 전체 성능 계산
# ==============================

end_time = time.time()
total_time = end_time - start_time

fps_total = frame_count / total_time

# ==============================
# 🔥 7. 로그 저장
# ==============================

with open(LOG_OUTPUT_PATH, "w") as f:

    f.write("===== 전체 성능 =====\n")
    f.write(f"Total Frames: {frame_count}\n")
    f.write(f"FPS: {fps_total:.2f}\n\n")

    f.write("===== 프레임 로그 =====\n")

    for log in frame_logs:
        f.write(
            f"Frame {log['frame']} | "
            f"Speed: {log['avg_speed']:.2f} | "
            f"Stopped: {log['stopped']} | "
            f"State: {log['state']} | "
            f"Risk: {log['risk']} | "
            f"InferTime: {log['inference_time']:.4f}\n"
        )

print("📊 로그 저장 완료")
print("🎬 영상 저장 완료")

cap.release()
out.release()
cv2.destroyAllWindows()