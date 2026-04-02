import os

labels_path = "../runs/detect/predict/labels"

# COCO 기준
CAR_CLASS_ID = 2

for file in os.listdir(labels_path):
    file_path = os.path.join(labels_path, file)

    with open(file_path, "r") as f:
        lines = f.readlines()

    filtered_lines = []

    for line in lines:
        class_id = int(line.split()[0])

        if class_id == CAR_CLASS_ID:
            # ⭐ class를 0으로 바꿔줌 (YOLO 학습용)
            new_line = line.replace("2", "0", 1)
            filtered_lines.append(new_line)

    with open(file_path, "w") as f:
        f.writelines(filtered_lines)

print("🚗 car만 필터링 완료!")