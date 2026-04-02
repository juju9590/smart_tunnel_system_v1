# 스마트 터널 시스템 - KPI 포함 최종 버전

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
# MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolov8s_tunnel/weights/best.pt")
MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolo11n_tunnel/weights/best.pt")

CONF = 0.25
IOU = 0.5

# ==============================
# 🔥 1. 출력 설정
# ==============================

now = datetime.now().strftime("%Y%m%d_%H%M")
model_name = f"kpi_final_{now}"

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

fps_video = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps_video, (width, height))

# ==============================
# 🔥 4. 변수 초기화
# ==============================

frame_logs = []        # 프레임 KPI 로그 저장
frame_count = 0

track_data = {}        # 좌표 저장 (속도 계산)
track_time = {}        # 최초 등장 프레임 (체류시간)

# ==============================
# 🔥 KPI 변수 (핵심)
# ==============================

fps_list = []          # FPS 저장
state_counter = {
    "NORMAL": 0,
    "CONGESTION": 0,
    "JAM": 0,
    "ACCIDENT SUSPECTED": 0
}

print("🚀 스마트 터널 시스템 시작")

# ==============================
# 🔥 5. 영상 처리 루프
# ==============================

while True:

    # 👉 FPS 계산용 시작 시간
    frame_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    # -----------------------------
    # 🔥 밝기 보정 (터널 환경 대응)
    # -----------------------------
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    # -----------------------------
    # 🔥 YOLO + ByteTrack 실행
    # -----------------------------
    results = model.track(
        frame,
        conf=CONF,
        iou=IOU,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    speeds = []
    dwell_times = []
    stopped_count = 0
    vehicle_count = 0

    # ==============================
    # 🔥 차량별 처리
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
        # 🔥 체류시간 계산
        # -----------------------------
        if track_id not in track_time:
            track_time[track_id] = frame_count

        dwell_time = frame_count - track_time[track_id]
        dwell_times.append(dwell_time)

        # -----------------------------
        # 🔥 속도 계산 (픽셀 기반)
        # -----------------------------
        if track_id not in track_data:
            track_data[track_id] = []

        track_data[track_id].append((cx, cy))

        if len(track_data[track_id]) > 2:
            track_data[track_id].pop(0)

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

        # 시각화
        label = f"ID:{track_id} S:{speed:.1f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # ==============================
    # 🔥 프레임 단위 KPI 계산
    # ==============================

    avg_speed = sum(speeds)/len(speeds) if speeds else 0
    avg_dwell = sum(dwell_times)/len(dwell_times) if dwell_times else 0

    speed_kmh_est = avg_speed * 15

    state = "NORMAL"
    risk = "LOW"

    if speed_kmh_est < 30:
        state = "JAM"
        risk = "MEDIUM"
    elif speed_kmh_est < 50:
        state = "CONGESTION"
        risk = "MEDIUM"

    if vehicle_count >= 8:
        risk = "HIGH"

    if avg_dwell > 30:
        risk = "HIGH"

    if stopped_count >= 2:
        state = "ACCIDENT SUSPECTED"
        risk = "CRITICAL"

    # 상태 카운트
    state_counter[state] += 1

    # ==============================
    # 🔥 FPS 계산
    # ==============================

    frame_end = time.time()
    fps_current = 1 / (frame_end - frame_start)
    fps_list.append(fps_current)

    # ==============================
    # 🔥 KPI 로그 저장 ⭐⭐⭐
    # ==============================

    frame_logs.append({
        "frame": frame_count,
        "fps": round(fps_current, 2),
        "speed": round(speed_kmh_est, 2),
        "vehicles": vehicle_count,
        "dwell": round(avg_dwell, 2),
        "state": state,
        "risk": risk
    })

    # ==============================
    # 🔥 화면 출력
    # ==============================

    x_pos = width - 300

    cv2.putText(frame, f"FPS: {fps_current:.1f}", (x_pos, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(frame, f"Speed: {speed_kmh_est:.1f}", (x_pos, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.putText(frame, f"Vehicles: {vehicle_count}", (x_pos, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(frame, f"Dwell: {avg_dwell:.1f}", (x_pos, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(frame, f"State: {state}", (x_pos, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"Risk: {risk}", (x_pos, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imshow("Smart Tunnel KPI System", frame)
    out.write(frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 🔥 6. 로그 저장
# ==============================

avg_fps = sum(fps_list) / len(fps_list) if fps_list else 0

with open(LOG_OUTPUT_PATH, "w") as f:

    # 프레임별 KPI 로그
    for log in frame_logs:
        f.write(
            f"[FRAME] {log['frame']} | "
            f"FPS:{log['fps']} | "
            f"Speed:{log['speed']} | "
            f"Vehicles:{log['vehicles']} | "
            f"Dwell:{log['dwell']} | "
            f"State:{log['state']} | "
            f"Risk:{log['risk']}\n"
        )

    # 🔥 전체 KPI 요약
    f.write("\n===== KPI SUMMARY =====\n")
    f.write(f"Avg FPS: {avg_fps:.2f}\n")
    f.write(f"State Distribution: {state_counter}\n")

# 종료
cap.release()
out.release()
cv2.destroyAllWindows()

print("📊 KPI 로그 저장 완료")
print("🎬 영상 저장 완료")