import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp


# ---------------- CONFIG ----------------
DATA_DIR = Path("./data")
NUM_CLASSES = 10
SAMPLES_PER_CLASS = 150  # New samples per class per run; existing images are never overwritten.
PREP_TIME = 3             # Seconds before capture starts for each class.
CAMERA_INDEX = 0
# ---------------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
camera_backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
cap = cv2.VideoCapture(CAMERA_INDEX, camera_backend)
stop_collection = False

try:
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")

    for class_id in range(NUM_CLASSES):
        class_dir = DATA_DIR / str(class_id)
        class_dir.mkdir(parents=True, exist_ok=True)
        existing_indices = [
            int(path.stem)
            for path in class_dir.glob("*.jpg")
            if path.stem.isdigit()
        ]
        next_index = max(existing_indices, default=-1) + 1

        print(f"\nPreparing to collect class {class_id}")
        print("Get your hand ready...")

        start_time = time.time()
        while time.time() - start_time < PREP_TIME:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Could not read a frame during the countdown.")
                stop_collection = True
                break

            display_frame = frame.copy()
            remaining = max(0, int(PREP_TIME - (time.time() - start_time)))
            cv2.putText(
                display_frame,
                f"Class {class_id} - starting in {remaining}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3,
            )
            cv2.imshow("Data Collection", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("Collection interrupted.")
                stop_collection = True
                break

        if stop_collection:
            break

        count = 0
        print(f"Collecting {SAMPLES_PER_CLASS} new samples...")

        while count < SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Could not read a frame during sample capture.")
                stop_collection = True
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            display_frame = frame.copy()

            if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 1:
                hand_landmarks = results.multi_hand_landmarks[0]
                img_path = class_dir / f"{next_index}.jpg"

                # Save the clean camera frame before adding anything to the display copy.
                if not cv2.imwrite(str(img_path), frame):
                    print(f"Could not save image: {img_path}")
                    stop_collection = True
                    break

                next_index += 1
                count += 1
                mp_drawing.draw_landmarks(
                    display_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                )
                cv2.putText(
                    display_frame,
                    f"Saved: {count}/{SAMPLES_PER_CLASS}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    display_frame,
                    "Show ONE clear hand",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Data Collection", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("Collection interrupted.")
                stop_collection = True
                break

        if stop_collection:
            break

        print(f"Class {class_id} completed ({count} new samples).")

    if not stop_collection:
        print("Dataset collection finished.")
finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
