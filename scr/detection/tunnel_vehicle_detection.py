from ultralytics import YOLO
import cv2

# ==============================
# 1. 모델 로드
# ==============================
model = YOLO("yolov8n.pt")  # s 또는 m 추천

# ==============================
# 2. 영상 입력
# ==============================
video_path = "tunnel_서울_1.mp4"  # 네 영상 파일

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

# ==============================
# 3. 차량 클래스 정의
# ==============================
VEHICLE_CLASSES = [2, 3, 5, 7]  
# 2: car, 3: motorcycle, 5: bus, 7: truck

print("🚀 차량 탐지 시작 (q 종료)")

# ==============================
# 4. 영상 루프
# ==============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("⚠️ 영상 종료")
        break

    # 🔥 밝기 보정 (터널 필수)
    frame = cv2.convertScaleAbs(frame, alpha=0.9, beta=-20)

    # CLAHE
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    frame = cv2.merge((cl,a,b))
    frame = cv2.cvtColor(frame, cv2.COLOR_LAB2BGR)

    h, w = frame.shape[:2]

    # ==============================
    # 🔥 ROI 설정 (핵심 ⭐⭐⭐⭐⭐)
    # ==============================
    y1 = int(h * 0.1)
    y2 = int(h * 0.7)

    x1 = int(w * 0.15)
    x2 = int(w * 0.75)

    roi = frame[y1:y2, x1:x2]

    # 🔥 여기 추가
    x_offset = x1
    y_offset = y1

    # ==============================
    # YOLO 탐지 (ROI만)
    # ==============================
    results = model(roi, conf=0.25, iou=0.5, imgsz=1280, verbose=False)
    print("탐지 개수:", len(results[0].boxes))

    # ==============================
    # 🔥 ROI 영역 표시 (노란색)
    # ==============================
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # ==============================
    # 🔥 탐지 결과 표시 (초록색)
    # ==============================
    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if conf < 0.25:
            continue

        # 👉 차량 + 유사 객체 포함
        if cls not in [2,3,5,7]:
            continue

        bx1, by1, bx2, by2 = map(int, box.xyxy[0])

        # 🔥 크기 필터
        area = (bx2 - bx1) * (by2 - by1)
        if area < 4000:
            continue


        # 좌표 복원
        bx1 += x_offset
        bx2 += x_offset
        by1 += y_offset
        by2 += y_offset

        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0,255,0), 2)

    # ==============================
    # 화면 출력
    # ==============================
    cv2.imshow("Full Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 종료")
        break

# ==============================
# 종료 처리
# ==============================
cap.release()
cv2.destroyAllWindows()