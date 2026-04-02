# 자동 분할 코드 (샘플데이터 300장을 train/val 8:2로 나누기)

import os
import random
import shutil

# 원본 경로
image_path = "../data/raw_auto/images"
label_path = "../data/raw_auto/labels"

# 저장 경로
train_img = "../data/dataset/images/train"
val_img = "../data/dataset/images/val"
train_lbl = "../data/dataset/labels/train"
val_lbl = "../data/dataset/labels/val"

# 폴더 생성
os.makedirs(train_img, exist_ok=True)
os.makedirs(val_img, exist_ok=True)
os.makedirs(train_lbl, exist_ok=True)
os.makedirs(val_lbl, exist_ok=True)

# 이미지 리스트 가져오기
images = [f for f in os.listdir(image_path) if f.endswith(".jpg")]

# 섞기
random.shuffle(images)

# 80:20 분할
split = int(len(images) * 0.8)

train_images = images[:split]
val_images = images[split:]

# 복사 함수
def move_files(image_list, img_dest, lbl_dest):
    for img in image_list:
        label = img.replace(".jpg", ".txt")

        shutil.copy(os.path.join(image_path, img), os.path.join(img_dest, img))

        if os.path.exists(os.path.join(label_path, label)):
            shutil.copy(os.path.join(label_path, label), os.path.join(lbl_dest, label))

# 실행
move_files(train_images, train_img, train_lbl)
move_files(val_images, val_img, val_lbl)

print("✅ train/val 분할 완료!")