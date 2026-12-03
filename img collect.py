import os
import cv2
import mediapipe as mp
import time

# ---------------- CONFIG ----------------
DATA_DIR = "./data"
NUM_CLASSES = 10
SAMPLES_PER_CLASS = 150   # increase from 100 → better accuracy
PREP_TIME = 3             # seconds before capture starts
CAMERA_INDEX = 0
# ---------------------------------------

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

for class_id in range(NUM_CLASSES):
    class_dir = os.path.join(DATA_DIR, str(class_id))
    os.makedirs(class_dir, exist_ok=True)

    print(f"\n📸 Preparing to collect class {class_id}")
    print("Get your hand ready...")

    start_time = time.time()
    while time.time() - start_time < PREP_TIME:
        ret, frame = cap.read()
        cv2.putText(
            frame,
            f"Class {class_id} - starting in {int(PREP_TIME - (time.time() - start_time))}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 255),
            3
        )
        cv2.imshow("Data Collection", frame)
        cv2.waitKey(1)

    count = 0
    print("Collecting samples...")

    while count < SAMPLES_PER_CLASS:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 1:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            img_path = os.path.join(class_dir, f"{count}.jpg")
            cv2.imwrite(img_path, frame)
            count += 1

            cv2.putText(
                frame,
                f"Saved: {count}/{SAMPLES_PER_CLASS}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
        else:
            cv2.putText(
                frame,
                "Show ONE clear hand",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("❌ Collection interrupted")
            cap.release()
            cv2.destroyAllWindows()
            exit()

    print(f"Class {class_id} completed")

cap.release()
cv2.destroyAllWindows()
print("\n Dataset collection finished!")
