# 추출된 프레임에서 랜덤으로 100장씩 추출하여 Sample_frames폴더에 재구성 (샘플링)


import os
import random
import shutil

input_root = "../data/frames"
output_root = "../data/sample_frames"

classes = ["normal", "congestion", "accident"]

sample_size = 100

for cls in classes:
    input_folder = os.path.join(input_root, cls)
    output_folder = os.path.join(output_root, cls)
    os.makedirs(output_folder, exist_ok=True)

    images = [f for f in os.listdir(input_folder) if f.endswith(".jpg")]

    # 🔥 랜덤으로 100개 선택
    selected = random.sample(images, min(sample_size, len(images)))

    for img in selected:
        src = os.path.join(input_folder, img)
        dst = os.path.join(output_folder, img)
        shutil.copy(src, dst)

    print(f"✅ {cls}: {len(selected)}장 샘플링 완료")

print("🎉 전체 샘플링 완료!")