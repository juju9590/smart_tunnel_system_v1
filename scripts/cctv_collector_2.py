# CCTV URL로 영상 크롤링 (API 대신 직접 URL 입력)


import cv2
import os

# ==============================
# 1. CCTV URL 직접 입력
# ==============================

CCTV_LIST = [
    {
        "name": "필봉산터널(동탄)",
        "url": "https://www.its.go.kr/map/cctv"
    },
    {
        "name": "필봉산터널(봉담)",
        "url": "https://www.its.go.kr/map/cctv"
    }
]

# ==============================
# 2. 저장 설정
# ==============================

BASE_SAVE_DIR = os.path.join("data", "raw_video")
os.makedirs(BASE_SAVE_DIR, exist_ok=True)

FRAME_INTERVAL = 30  # 1초마다 저장

# ==============================
# 3. CCTV 실행 함수
# ==============================

def run_cctv(cctv_name, cctv_url):
    print(f"\n🎥 CCTV 실행: {cctv_name}")

    save_dir = os.path.join(BASE_SAVE_DIR, cctv_name)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(cctv_url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        print(f"❌ 연결 실패: {cctv_name}")
        return

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("⚠️ 프레임 끊김 → 재연결 시도")
            cap.release()
            cap = cv2.VideoCapture(cctv_url, cv2.CAP_FFMPEG)
            continue

        frame = cv2.resize(frame, (640, 360))

        # 🔥 1초마다 저장
        if frame_count % FRAME_INTERVAL == 0:
            filename = os.path.join(save_dir, f"{cctv_name}_{saved_count:05d}.jpg")
            cv2.imwrite(filename, frame)
            print(f"💾 저장: {filename}")
            saved_count += 1

        frame_count += 1

        cv2.imshow(cctv_name, frame)

        # q 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("🛑 종료")
            break

    cap.release()
    cv2.destroyAllWindows()


# ==============================
# 4. 실행
# ==============================

if __name__ == "__main__":

    for cctv in CCTV_LIST:
        run_cctv(cctv["name"], cctv["url"])