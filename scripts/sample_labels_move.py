# 샘플 라벨링 된 이미지를 data/labels 폴더로 옮기는 코드

import os
import shutil

src_labels = "runs/detect/predict/labels"  # ← 최신 폴더로 수정!
dst_root = "../data/labels"

classes = ["normal", "congestion", "accident"]

for cls in classes:
    img_folder = f"../data/sample_frames/{cls}"
    label_folder = os.path.join(dst_root, cls)
    os.makedirs(label_folder, exist_ok=True)

    for img_name in os.listdir(img_folder):
        txt_name = img_name.replace(".jpg", ".txt")

        src_path = os.path.join(src_labels, txt_name)
        dst_path = os.path.join(label_folder, txt_name)

        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)

print("✅ 라벨 이동 완료!")