# 자동라벨링 폴더 에서 car/bus/truck ==> 모두 car로 변경
# 왜냐하면 차량수만 필요하기 때문에...

import os

labels_path = "./runs/detect/predict/labels"

VEHICLE_CLASSES = [2, 5, 7]

for file in os.listdir(labels_path):
    file_path = os.path.join(labels_path, file)

    with open(file_path, "r") as f:
        lines = f.readlines()

    filtered_lines = []

    for line in lines:
        class_id = int(line.split()[0])

        if class_id in VEHICLE_CLASSES:
            new_line = line.replace(str(class_id), "0", 1)
            filtered_lines.append(new_line)

    with open(file_path, "w") as f:
        f.writelines(filtered_lines)

print("🚗 차량 통합 완료!")