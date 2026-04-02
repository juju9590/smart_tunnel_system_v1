from ultralytics import YOLO
import cv2

# ==============================
# 1. 모델 로드
# ==============================
model = YOLO("yolov8n.pt")  # 속도 최적

# ==============================
# 2. 영상 입력
# ==============================
video_path = "tunnel_서울_1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

print("🚀 차량 추적 시작 (q 종료)")

#  루프 밖
total_ids = set()

# ==============================
# 3. 영상 루프
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ==============================
    # 전처리 (야간 터널)
    # ==============================
    
    # 밝기 안정화
    frame = cv2.convertScaleAbs(frame, alpha=0.7, beta=-40)

    # 대비 강화 (CLAHE)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)

    frame = cv2.merge((cl, a, b))
    frame = cv2.cvtColor(frame, cv2.COLOR_LAB2BGR)


    h, w = frame.shape[:2]

    # ==============================
    # ROI 설정 (최적화 버전)
    # ==============================
    y1 = int(h * 0.1)
    y2 = int(h * 0.7)

    x1 = int(w * 0.15)
    x2 = int(w * 0.75)

    roi = frame[y1:y2, x1:x2]

    # offset
    x_offset = x1
    y_offset = y1

    # ROI 시각화
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,255), 2)

    # ==============================
    # YOLO + ByteTrack
    # ==============================
    results = model.track(
        roi,
        conf=0.2,       #  노이즈 제거
        iou=0.7,        #  중복 제거
        imgsz=960,
        persist=True,
        verbose=False
    )
    
    # ==============================
    # 루프 안
    # ==============================
    
    #  현재 프레임 차량 ID 저장
    current_ids = set()

    # ==============================
    #  결과 처리
    # ==============================
    if results[0].boxes is not None:

        for box in results[0].boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # 차량만
            if cls not in [2,3,5,7,9]:
                continue

            if box.id is None:
                continue

            # ID
            track_id = int(box.id[0])

            bx1, by1, bx2, by2 = map(int, box.xyxy[0])

            # ==============================
            #  후처리 (핵심 ⭐⭐⭐⭐⭐)
            # ==============================

            # 1. 크기 필터 (작은 노이즈 제거)
            area = (bx2 - bx1) * (by2 - by1)
            if area < 1500:
                continue

            # 2. 비율 필터 (트럭 분할 방지)
            w_box = bx2 - bx1
            h_box = by2 - by1

            if h_box == 0:
                continue

            ratio = w_box / h_box

            if ratio < 0.2:
                continue

            # 탐지 루프 안
            current_ids.add(track_id)
            total_ids.add(track_id)

            # ==============================
            # 좌표 복원
            # ==============================
            bx1 += x_offset
            bx2 += x_offset
            by1 += y_offset
            by2 += y_offset

            # ==============================
            # 시각화
            # ==============================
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
    # 🔥 차량 수 로그
    # ==============================
    vehicle_count = len(current_ids)
    total_count = len(total_ids)

    print(f"🚗 현재 차량 수: {vehicle_count}")

    # 화면 표시(누적)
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