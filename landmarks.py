import pickle
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp

from features import extract_landmarks


DATA_DIR = Path("./data")
OUTPUT_PATH = Path("data.pickle")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.5)
data = []
labels = []
samples_by_class = Counter()
images_by_class = Counter()

try:
    class_dirs = sorted(
        path for path in DATA_DIR.iterdir() if path.is_dir()
    )

    for class_dir in class_dirs:
        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            images_by_class[class_dir.name] += 1
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 1:
                hand_landmarks = results.multi_hand_landmarks[0]
                data.append(extract_landmarks(hand_landmarks))
                labels.append(class_dir.name)
                samples_by_class[class_dir.name] += 1

    with OUTPUT_PATH.open("wb") as output_file:
        pickle.dump({"data": data, "labels": labels}, output_file)
finally:
    hands.close()

for class_dir in class_dirs:
    class_id = class_dir.name
    print(
        f"Class {class_id}: {samples_by_class[class_id]} samples "
        f"from {images_by_class[class_id]} images"
    )
print(f"Total: {len(data)} samples, {len(labels)} labels saved to {OUTPUT_PATH}")
