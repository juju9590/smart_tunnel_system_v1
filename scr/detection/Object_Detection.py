from ultralytics import YOLO
import cv2

# ==============================
# 1. 모델 (여기 바꿔가면서 테스트)
# ==============================
model = YOLO("yolov8n.pt")  
# model = YOLO("yolov8s.pt") 
# model = YOLO("yolov8m.pt") 
# 👉 n / s / m 바꿔보면서 비교해

# ==============================
# 2. 영상
# ==============================
video_path = "tunnel_서울_1.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 영상 열기 실패")
    exit()

print("🚀 탐지 테스트 시작 (q 종료)")

# ==============================
# 3. 루프
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 절대 전처리 하지마 (지금 단계에서는)
    # frame 그대로 사용

    # ==============================
    # 🔥 YOLO 탐지 ONLY
    # ==============================
    results = model(
        frame,
        conf=0.15,      # 🔥 낮게 (많이 잡게)
        imgsz=1280,     # 🔥 크게 (작은 차량 살림)
        verbose=False
    )

    count = 0

    if results[0].boxes is not None:
        for box in results[0].boxes:

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # 차량 클래스만
            if cls in [2,3,5,7]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # 박스
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

                # 라벨
                cv2.putText(
                    frame,
                    f"{cls}:{conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    2
                )

                count += 1

    print(f"🚗 탐지 수: {count}")

    cv2.putText(
        frame,
        f"Detected: {count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Detection Debug", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()