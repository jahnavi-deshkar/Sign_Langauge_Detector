import pickle
import sys

import cv2
import mediapipe as mp
import numpy as np
from features import extract_landmarks


MIN_CONFIDENCE = 0.55
HUD_HEIGHT = 112


def draw_hud(frame, sign, confidence, last_spoken):
    height, width, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, HUD_HEIGHT), (24, 30, 38), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

    confidence_text = "--" if confidence is None else f"{confidence:.0%}"
    cv2.putText(
        frame,
        f"Sign: {sign}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Confidence: {confidence_text}    Last Spoken: {last_spoken}",
        (16, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (220, 230, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(frame, (0, height - 30), (width, height), (24, 30, 38), -1)
    cv2.putText(
        frame,
        "Press 'q' or Esc to quit",
        (16, height - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def draw_sign_badge(frame, box, sign, confidence):
    x1, y1, _, _ = box
    height, width, _ = frame.shape
    confidence_text = "--" if confidence is None else f"{confidence:.0%}"
    text = f"{sign}  {confidence_text}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 2
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    badge_width = min(width, text_size[0] + 20)
    badge_height = text_size[1] + baseline + 12
    badge_x = max(0, min(x1, width - badge_width))
    badge_y = max(HUD_HEIGHT + 4, y1 - badge_height - 6)
    badge_y = min(badge_y, max(HUD_HEIGHT + 4, height - 34 - badge_height))
    color = (0, 135, 45) if confidence is None or confidence >= MIN_CONFIDENCE else (0, 95, 190)
    cv2.rectangle(
        frame,
        (badge_x, badge_y),
        (badge_x + badge_width, badge_y + badge_height),
        color,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (badge_x + 10, badge_y + text_size[1] + 5),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


print("Classifier started")

with open("./model.p", "rb") as model_file:
    model_dict = pickle.load(model_file)
model = model_dict["model"]

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
camera_backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
capture = cv2.VideoCapture(0, camera_backend)
if sys.platform == "win32" and not capture.isOpened():
    capture.release()
    capture = cv2.VideoCapture(0)

labels_dict = {
    0: "hello",
    1: "i love you",
    2: "yes",
    3: "good",
    4: "bad",
    5: "okay",
    6: "you",
    7: "i/i'm",
    8: "why",
    9: "no",
}

try:
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam 0. Check camera permissions and availability.")

    while True:
        ret, frame = capture.read()
        if not ret or frame is None:
            print("Could not read a frame from the webcam.")
            break

        height, width, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        sign = "No hand detected"
        confidence = None
        box = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 180, 0), thickness=2),
            )

            features = extract_landmarks(hand_landmarks)
            x_coords = [landmark.x for landmark in hand_landmarks.landmark]
            y_coords = [landmark.y for landmark in hand_landmarks.landmark]
            x1 = max(0, min(width - 1, int(min(x_coords) * width) - 10))
            y1 = max(0, min(height - 1, int(min(y_coords) * height) - 10))
            x2 = max(0, min(width - 1, int(max(x_coords) * width) + 10))
            y2 = max(0, min(height - 1, int(max(y_coords) * height) + 10))
            box = (x1, y1, x2, y2)

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([np.asarray(features)])[0]
                class_index = int(np.argmax(probabilities))
                predicted_class = int(model.classes_[class_index])
                confidence = float(probabilities[class_index])
            else:
                predicted_class = int(model.predict([np.asarray(features)])[0])

            sign = labels_dict[predicted_class]
            if confidence is not None and confidence < MIN_CONFIDENCE:
                sign = "Uncertain"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 80), 2)
            draw_sign_badge(frame, box, sign, confidence)

        draw_hud(frame, sign, confidence, "—")
        cv2.imshow("Handy", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
finally:
    capture.release()
    hands.close()
    cv2.destroyAllWindows()
