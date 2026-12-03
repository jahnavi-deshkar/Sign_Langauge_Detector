import pickle

import cv2
import mediapipe as mp
import numpy as np
from features import extract_landmarks


print("Classifier started")

with open("./model.p", "rb") as model_file:
    model_dict = pickle.load(model_file)
model = model_dict["model"]

capture = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(
    static_image_mode=False,
    min_detection_confidence=0.9,
    min_tracking_confidence=0.9,
)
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
        raise RuntimeError("Could not open the webcam.")

    while True:
        ret, frame = capture.read()
        if not ret or frame is None:
            print("Could not read a frame from the webcam.")
            break

        height, width, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                # Keep the existing raw (x, y) feature order for model.p.
                data_aux = []
                x_coords = []
                y_coords = []
                for landmark in hand_landmarks.landmark:
                    x = landmark.x
                    y = landmark.y
                    data_aux.extend((x, y))
                    x_coords.append(x)
                    y_coords.append(y)

                x1 = max(0, min(width - 1, int(min(x_coords) * width) - 10))
                y1 = max(0, min(height - 1, int(min(y_coords) * height) - 10))
                x2 = max(0, min(width - 1, int(max(x_coords) * width) - 10))
                y2 = max(0, min(height - 1, int(max(y_coords) * height) - 10))

                prediction = model.predict([np.asarray(data_aux)])
                predicted_sign = labels_dict[int(prediction[0])]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)

                font = cv2.FONT_HERSHEY_SIMPLEX
                text_size, baseline = cv2.getTextSize(predicted_sign, font, 1.3, 3)
                text_x = max(0, min(x1, width - text_size[0]))
                text_y = max(text_size[1], min(y1 - 10, height - baseline))
                cv2.putText(
                    frame,
                    predicted_sign,
                    (text_x, text_y),
                    font,
                    1.3,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                frame,
                "No hand detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

        cv2.imshow("Handy", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
finally:
    capture.release()
    hands.close()
    cv2.destroyAllWindows()
