# 유튜브 등 링크로 된 영상을 영상 파일로 다운받는 코드


import subprocess
import os
import time

# ==============================
# 1. CCTV 리스트 (이름 + URL)
# ==============================
cctv_list = [
    ("부산", "http://cctvsec.ktict.co.kr/8146/1yG/jBaxtqYMSBUzajg1Qa6K1nz59U6BUlBwUdzwdLjLHFhLuzK+dlTVxvtNfc8yYw9Y/UXT/rW3fpFNpvTlXNIM6nsrGyLWgQNbXpvxYug="),
    ("서울", "http://cctvsec.ktict.co.kr/8147/4bKAFxcKpx+xdsb/8QZQuT5BJ27eFH7BBGbPOP7Wh5TtXXpLUEoEJjqTeMv5PQ6nz6b0gAvSN8vcS+oHdR5uDDFVeEjk1kwaMiQmHssvu9c="),
    ("서울2", "http://cctvsec.ktict.co.kr/8512/dFipjS5WgSdt/iRtxw5Jm17FgYlWTZRo9LRLOGcTrJIC+6VtzFtxFkdq2tcjpvLkaI0SVw4jWZfYEEJl8ORl8FjT+l1knFmyZ9tNPwmuhH4=")
]

# ==============================
# 2. 파일명 생성 함수
# ==============================
def get_filename(direction):
    i = 1
    while True:
        filename = f"tunnel_{direction}_{i}.mp4"
        if not os.path.exists(filename):
            return filename
        i += 1

# ==============================
# 3. 순차 실행
# ==============================
for direction, url in cctv_list:
    print(f"\n🎥 [{direction}] CCTV 녹화 시작")

    filename = get_filename(direction)

    # ==============================
    # FFmpeg 명령어
    # ==============================
    command = [
        "ffmpeg",
        "-y",                 # 덮어쓰기 허용
        "-i", url,            # 입력 스트림
        "-t", "60",           # 60초 녹화
        "-c:v", "copy",       # 인코딩 없이 복사
        filename
    ]

    try:
        process = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"✅ 저장 완료: {filename}")

    except Exception as e:
        print(f"❌ 오류 발생: {e}")

    # 서버 부하 방지 (잠깐 쉬기)
    time.sleep(2)

print("\n🎉 모든 CCTV 저장 완료")