from ultralytics import YOLO
import cv2

# ==============================
# 1. 모델 로드 (⭐ 정확도 우선)
# ==============================
model = YOLO("yolov8n.pt")   # 🔥 n → s 변경

# ==============================
# 2. 영상 입력
# ==============================
video_path = "tunnel_서울_1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

print("🚀 차량 추적 시작 (q 종료)")

# ==============================
# 🔥 누적 차량 ID (루프 밖!!)
# ==============================
total_ids = set()

# ==============================
# 3. 영상 루프
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ==============================
    # 🔥 전처리 (야간 최적화)
    # ==============================
    frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)

    frame = cv2.merge((cl, a, b))
    frame = cv2.cvtColor(frame, cv2.COLOR_LAB2BGR)

    h, w = frame.shape[:2]

    # ==============================
    # 🔥 ROI (조금 넓힘)
    # ==============================
    y1 = int(h * 0.1)
    y2 = int(h * 0.75)

    x1 = int(w * 0.05)
    x2 = int(w * 0.75)

    roi = frame[y1:y2, x1:x2]

    x_offset = x1
    y_offset = y1

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,255), 2)

    # ==============================
    # 🔥 YOLO + ByteTrack
    # ==============================
    results = model.track(
        roi,
        conf=0.15,       # 🔥 낮춤 (더 잡기)
        iou=0.7,
        imgsz=1280,      # 🔥 해상도 증가
        persist=True,
        verbose=False
    )

    # 현재 프레임 ID
    current_ids = set()

    # ==============================
    # 🔥 결과 처리
    # ==============================
    if results[0].boxes is not None:

        for box in results[0].boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # 차량 클래스
            if cls not in [2,3,5,7]:
                continue

            if box.id is None:
                continue

            track_id = int(box.id[0])

            bx1, by1, bx2, by2 = map(int, box.xyxy[0])

            # ==============================
            # 🔥 필터 완화 (핵심)
            # ==============================
            area = (bx2 - bx1) * (by2 - by1)
            if area < 1000:
                continue

            w_box = bx2 - bx1
            h_box = by2 - by1

            if h_box == 0:
                continue

            ratio = w_box / h_box
            if ratio < 0.15:
                continue

            # ID 저장
            current_ids.add(track_id)
            total_ids.add(track_id)

            # 좌표 복원
            bx1 += x_offset
            bx2 += x_offset
            by1 += y_offset
            by2 += y_offset

            # 박스
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0,255,0), 2)

            cv2.putText(
                frame,
                f"ID {track_id}",
                (bx1, by1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

    # ==============================
    # 🔥 차량 수
    # ==============================
    current_count = len(current_ids)
    total_count = len(total_ids)

    print(f"🚗 현재 차량 수: {current_count}")

    # 화면 표시 (누적)
    cv2.putText(
        frame,
        f"Total Vehicles: {total_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    # ==============================
    # 출력
    # ==============================
    cv2.imshow("Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 종료
# ==============================
cap.release()
cv2.destroyAllWindows()