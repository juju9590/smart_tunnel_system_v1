# YOLOv8s + ByteTrack 기반 속도 측정 시스템 테스트 (차량ID추적 + 속도 계산 + 정체/사고 판단 + 위험도 판단 + 화면 표시)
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

VIDEO_PATH = os.path.join(BASE_DIR, "data/raw_video/test_tunnel_성산방면(양평교).mp4")
MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolov8s_tunnel/weights/best.pt")

CONF = 0.25
IOU = 0.5

# ==============================
# 🔥 1. 출력 설정
# ==============================

now = datetime.now().strftime("%Y%m%d_%H%M")
model_name = f"yolov8s_full_{now}"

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
# 🔥 4. 변수 초기화
# ==============================

frame_logs = []
frame_count = 0

track_data = {}   # 🔥 위치 추적 (속도용)
track_time = {}   # 🔥 최초 등장 프레임 (체류시간용)

start_time = time.time()

print("🚀 스마트 터널 시스템 시작")

# ==============================
# 🔥 5. 영상 처리 루프
# ==============================

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # -----------------------------
    # 🔥 밝기 보정 (터널 대응)
    # -----------------------------
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    # -----------------------------
    # 🔥 YOLO + ByteTrack
    # -----------------------------
    t1 = time.time()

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

    speeds = []
    dwell_times = []
    stopped_count = 0
    vehicle_count = 0

    # ==============================
    # 🔥 탐지 + 추적 + 분석
    # ==============================

    for box in results[0].boxes:

        if box.id is None:
            continue

        track_id = int(box.id[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        vehicle_count += 1

        # -----------------------------
        # 🔥 체류시간 기록
        # -----------------------------
        if track_id not in track_time:
            track_time[track_id] = frame_count

        dwell_time = frame_count - track_time[track_id]
        dwell_times.append(dwell_time)

        # -----------------------------
        # 🔥 위치 저장 (속도용)
        # -----------------------------
        if track_id not in track_data:
            track_data[track_id] = []

        track_data[track_id].append((cx, cy))

        if len(track_data[track_id]) > 2:
            track_data[track_id].pop(0)

        # -----------------------------
        # 🔥 속도 계산
        # -----------------------------
        speed = 0

        if len(track_data[track_id]) == 2:
            p1, p2 = track_data[track_id]
            speed = ((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2) ** 0.5
            speeds.append(speed)

        # -----------------------------
        # 🔥 정지 차량 판단
        # -----------------------------
        if speed < 2:
            stopped_count += 1

        # 박스 표시
        label = f"ID:{track_id} S:{speed:.1f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # ==============================
    # 🔥 평균 값 계산
    # ==============================

    avg_speed = sum(speeds)/len(speeds) if speeds else 0
    avg_dwell = sum(dwell_times)/len(dwell_times) if dwell_times else 0

    # 👉 km/h처럼 보이게 스케일링 (픽셀기준이지만, 실제 속도와 비례)
    speed_kmh_est = avg_speed * 15

    # ==============================
    # 🔥 상태 + 위험도 판단 (핵심🔥)
    # ==============================

    state = "NORMAL"
    risk = "LOW"

    # -----------------------------
    # 🔥 속도 기반
    # -----------------------------
    if speed_kmh_est < 30:
        state = "JAM"
        risk = "MEDIUM"

    elif speed_kmh_est < 50:
        state = "CONGESTION"
        risk = "MEDIUM"

    # -----------------------------
    # 🔥 밀집도 기반
    # -----------------------------
    if vehicle_count >= 8:
        risk = "HIGH"

    # -----------------------------
    # 🔥 체류시간 기반
    # -----------------------------
    if avg_dwell > 30:
        risk = "HIGH"

    # -----------------------------
    # 🔥 사고 의심
    # -----------------------------
    if stopped_count >= 2:
        state = "ACCIDENT SUSPECTED"
        risk = "CRITICAL"

    # ==============================
    # 🔥 화면 표시 (오른쪽 상단)
    # ==============================

    x_pos = width - 300

    cv2.putText(frame, f"Speed: {speed_kmh_est:.1f} km/h", (x_pos, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(frame, f"Vehicles: {vehicle_count}", (x_pos, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.putText(frame, f"Dwell: {avg_dwell:.1f}", (x_pos, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(frame, f"State: {state}", (x_pos, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"Risk: {risk}", (x_pos, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    # ==============================
    # 🔥 로그 저장
    # ==============================

    frame_logs.append({
    "frame": frame_count,
    "id": track_id,              # 추가
    "speed": speed,
    "speed_kmh": speed * 15,
    "dwell_time": dwell_time,
    "stopped": speed < 2,
    "state": state,
    "risk": risk
    })

    frame_count += 1

    cv2.imshow("Smart Tunnel System", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 🔥 종료 처리
# ==============================

cap.release()
out.release()
cv2.destroyAllWindows()

print("📊 로그 저장 완료")
print("🎬 영상 저장 완료")