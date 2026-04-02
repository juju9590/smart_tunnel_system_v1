# ============================================
# 스마트 터널 시스템 v5 (최종 안정화 + KPI 분석)
# - 하단 좌표 기반 속도 계산
# - 이동 평균 (5프레임)
# - 속도 이상값 제거
# - 픽셀 속도 기준
# - 차량 ID 로그 포함
# - KPI (FPS / Vehicles / Zero Ratio / State)
# ============================================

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

# 👉 모델바꾸기
MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolo11n_tunnel/weights/best.pt")
# MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/yolov8s_tunnel/weights/best.pt")

CONF = 0.10
IOU = 0.5

# ==============================
# 🔥 1. 출력 설정
# ==============================

now = datetime.now().strftime("%Y%m%d_%H%M")

# 👉 모델이름 바꾸기
model_type = "11n"   # 또는 "8s" 
model_name = f"v5-1_{model_type}_{now}"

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

frame_logs = []
frame_count = 0

# 차량 트래킹 정보
track_data = {}

# KPI 수집용
fps_list = []
vehicle_counts = []
zero_vehicle_frames = 0

state_counter = {
    "NORMAL": 0,
    "CONGESTION": 0,
    "JAM": 0,
    "ACCIDENT SUSPECTED": 0,
    "NO DATA": 0
}

# ==============================
# 🔥 5. 파라미터
# ==============================

MAX_PIXEL_SPEED = 50
SPEED_HISTORY_LEN = 5

print("🚀 v5 시스템 시작")

# ==============================
# 🔥 6. 메인 루프
# ==============================

while True:

    frame_start = time.time()

    ret, frame = cap.read()    
    if not ret:
        break

    # 리사이징
    frame = cv2.resize(frame, (640, 360)) 

    # 터널 밝기 보정
    frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=30)

    # YOLO + ByteTrack
    results = model.track(
        frame,
        conf=CONF,
        iou=IOU,
        imgsz=640, # 속도 위해 사이즈 줄이기
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    speeds = []
    vehicle_count = 0
    current_ids = []

    # ==============================
    # 🔥 차량별 처리
    # ==============================

    for box in results[0].boxes:

        if box.id is None:
            continue

        track_id = int(box.id[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # 🔥 하단 좌표 기준 (중요)
        cx = (x1 + x2) // 2
        cy = y2

        vehicle_count += 1
        current_ids.append(track_id)

        # 초기화
        if track_id not in track_data:
            track_data[track_id] = {
                "positions": [],
                "speed_history": []
            }

        track_data[track_id]["positions"].append((cx, cy))

        if len(track_data[track_id]["positions"]) > 2:
            track_data[track_id]["positions"].pop(0)

        speed = 0

        # 🔥 속도 계산 + 안정화
        if len(track_data[track_id]["positions"]) == 2:
            p1, p2 = track_data[track_id]["positions"]

            raw_speed = ((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2) ** 0.5

            # 이상값 제거
            if raw_speed < MAX_PIXEL_SPEED:
                track_data[track_id]["speed_history"].append(raw_speed)

            # 이동 평균 유지
            if len(track_data[track_id]["speed_history"]) > SPEED_HISTORY_LEN:
                track_data[track_id]["speed_history"].pop(0)

            if track_data[track_id]["speed_history"]:
                speed = sum(track_data[track_id]["speed_history"]) / len(track_data[track_id]["speed_history"])

            speeds.append(speed)

        # 시각화
        label = f"ID:{track_id} S:{speed:.1f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # ==============================
    # 🔥 KPI 수집 (루프 안에서는 기록만!)
    # ==============================

    vehicle_counts.append(vehicle_count)

    if vehicle_count == 0:
        zero_vehicle_frames += 1

    # 평균 속도
    avg_speed = sum(speeds)/len(speeds) if speeds else 0

    # 상태 판단
    state = "NORMAL"
    risk = "LOW"

    if vehicle_count == 0:
        state = "NO DATA"
        risk = "LOW"
    else:
        if avg_speed < 5:
            state = "JAM"
            risk = "MEDIUM"
        elif avg_speed < 20:
            state = "CONGESTION"
            risk = "MEDIUM"

    state_counter[state] += 1

    # FPS 계산 (프레임 끝에서!)
    frame_end = time.time()
    fps_current = 1 / (frame_end - frame_start)
    fps_list.append(fps_current)

    # 로그 저장
    frame_logs.append({
        "frame": frame_count,
        "fps": round(fps_current, 2),
        "speed": round(avg_speed, 2),
        "vehicles": vehicle_count,
        "ids": current_ids,
        "state": state,
        "risk": risk
    })

    # 화면 출력
    x_pos = width - 350

    cv2.putText(frame, f"FPS: {fps_current:.1f}", (x_pos, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(frame, f"Speed(px): {avg_speed:.1f}", (x_pos, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.putText(frame, f"Vehicles: {vehicle_count}", (x_pos, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(frame, f"State: {state}", (x_pos, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"Risk: {risk}", (x_pos, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imshow("Smart Tunnel v5", frame)
    out.write(frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 🔥 7. KPI 계산 (루프 끝난 후!)
# ==============================

avg_fps = sum(fps_list) / len(fps_list) if fps_list else 0
avg_vehicle = sum(vehicle_counts) / len(vehicle_counts) if vehicle_counts else 0
zero_ratio = zero_vehicle_frames / len(vehicle_counts) if vehicle_counts else 0

# ==============================
# 🔥 8. 로그 저장
# ==============================

# ==============================
# 🔥 CSV 저장 (데이터용)
# ==============================

csv_path = LOG_OUTPUT_PATH.replace(".txt", ".csv")

with open(csv_path, "w") as f:

    f.write("frame,fps,speed,vehicles,ids,state,risk\n")

    for log in frame_logs:
        f.write(
            f"{log['frame']},"
            f"{log['fps']},"
            f"{log['speed']},"
            f"{log['vehicles']},"
            f"{str(log['ids'])},"
            f"{log['state']},"
            f"{log['risk']}\n"
        )


# ==============================
# 🔥 KPI 요약 (별도 txt)
# ==============================

summary_path = LOG_OUTPUT_PATH.replace(".txt", "_summary.txt")

with open(summary_path, "w") as f:

    f.write("===== KPI SUMMARY =====\n")

    total_frames = len(vehicle_counts)

    # 안전 처리
    if total_frames > 0:
        avg_vehicle = sum(vehicle_counts) / total_frames
        zero_ratio = zero_vehicle_frames / total_frames
        detection_rate = 1 - zero_ratio
    else:
        avg_vehicle = 0
        zero_ratio = 0
        detection_rate = 0

    f.write(f"Total Frames: {total_frames}\n")
    f.write(f"Avg FPS: {avg_fps:.2f}\n")
    f.write(f"Avg Vehicles: {avg_vehicle:.2f}\n")
    f.write(f"Zero Vehicle Ratio: {zero_ratio:.2f}\n")
    f.write(f"Detection Rate: {detection_rate:.2f}\n")

    # 보기 좋게 출력
    f.write("State Distribution:\n")
    for k, v in state_counter.items():
        f.write(f"  {k}: {v}\n")

cap.release()
out.release()
cv2.destroyAllWindows()
