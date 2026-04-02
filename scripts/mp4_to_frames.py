# 다운받은 영상을 1FPS 추출 코드
# data/raw_video/3개폴더(영상) >>> data/frames/3개폴더(이미지)로 추출



import cv2
import os

input_root = "../data/raw_video"
output_root = "../data/frames"

classes = ["normal", "congestion", "accident"]

for cls in classes:
    input_folder = os.path.join(input_root, cls)
    output_folder = os.path.join(output_root, cls)
    os.makedirs(output_folder, exist_ok=True)

    for video_file in os.listdir(input_folder):
        video_path = os.path.join(input_folder, video_file)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps == 0:
            print(f"❌ FPS 못읽음: {video_file}")
            continue

        frame_interval = int(fps)  # ⭐ 1초 = fps 프레임

        count = 0
        saved = 0

        video_name = os.path.splitext(video_file)[0]

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if count % frame_interval == 0:
                filename = f"{output_folder}/{video_name}_{saved:04d}.jpg"
                cv2.imwrite(filename, frame)
                saved += 1

            count += 1

        cap.release()
        print(f"✅ 완료: {video_file} → {saved}장")

print("🎉 전체 영상 프레임 추출 완료!")