# ITS 교통 CCTV 영상 크롤링 (API노출주의)


import requests
import xml.etree.ElementTree as ET
import cv2
import os

# ==============================
# 1. 설정
# ==============================
API_KEY = "YOUR_API_KEY_HERE"

API_URL = f"https://openapi.its.go.kr:9443/cctvInfo?apiKey={API_KEY}&type=ex&cctvType=1&minX=124.0&maxX=132.0&minY=33.0&maxY=39.0&getType=xml"

TARGET_TUNNELS = ["필봉산터널"]

# 🔥 저장 경로 (정체니까 jam)
SAVE_DIR = os.path.join("data", "cctv_frames", "jam")
os.makedirs(SAVE_DIR, exist_ok=True)

FRAME_INTERVAL = 30  # 1초마다 저장
frame_count = 0

# ==============================
# 2. API 호출
# ==============================
print("📡 CCTV 데이터 요청 중...")
res = requests.get(API_URL)

if res.status_code != 200:
    print("❌ API 호출 실패")
    exit()

root = ET.fromstring(res.content)

# ==============================
# 3. 후보 필터링
# ==============================
print("🔍 터널 검색 중...")

candidates = []

for data in root.findall("data"):
    name = data.findtext("cctvname", "").replace(";", "").strip()
    url = data.findtext("cctvurl", "")

    if any(tunnel in name for tunnel in TARGET_TUNNELS):
        candidates.append((name, url))

if len(candidates) == 0:
    print("❌ 해당 터널 CCTV 없음")
    exit()

print(f"✅ 후보 {len(candidates)}개 발견")

# ==============================
# 4. 후보 리스트 출력
# ==============================
for i, (name, _) in enumerate(candidates):
    print(f"{i}: {name}")

# ==============================
# 5. 선택 (수동/자동)
# ==============================
selected_url = None
selected_name = None

try:
    choice = input("👉 사용할 번호 선택 (엔터 = 자동): ")

    # 수동 선택
    if choice != "":
        choice = int(choice)
        selected_name, selected_url = candidates[choice]
        print(f"🎯 수동 선택: {selected_name}")
        print("📡 URL:", selected_url)

    # 자동 선택
    else:
        print("🤖 자동 선택 진행...")

        for name, url in candidates:
            print(f"🔎 테스트 중: {name}")

            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            ret, frame = cap.read()
            cap.release()

            if ret:
                selected_name = name
                selected_url = url
                print(f"🎯 자동 선택: {name}")
                print("📡 URL:", selected_url)
                break

except:
    print("⚠️ 입력 오류 → 자동 선택")

    for name, url in candidates:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        ret, frame = cap.read()
        cap.release()

        if ret:
            selected_name = name
            selected_url = url
            break

# ==============================
# 6. 실행
# ==============================
if selected_url is None:
    print("❌ 사용 가능한 CCTV 없음")
    exit()

print(f"🎥 CCTV 실행: {selected_name}")

cap = cv2.VideoCapture(selected_url, cv2.CAP_FFMPEG)

# ==============================
# 7. 프레임 저장 + 화면 출력
# ==============================
while True:
    ret, frame = cap.read()

    if not ret:
        print("⚠️ 프레임 끊김")
        break

    frame = cv2.resize(frame, (640, 360))

    # 🔥 1초마다 저장
    if frame_count % FRAME_INTERVAL == 0:
        filename = os.path.join(SAVE_DIR, f"frame_{frame_count:05d}.jpg")
        cv2.imwrite(filename, frame)
        print(f"💾 저장: {filename}")

    frame_count += 1

    cv2.imshow("Tunnel CCTV", frame)

    # q 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 종료")
        break

cap.release()
cv2.destroyAllWindows()