import pickle
import queue
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
from features import extract_landmarks


class TextToAudio:
    """Speak the newest prediction on a dedicated worker thread."""

    def __init__(self, voice=None, rate: int = 200, volume: float = 1.0):
        self.voice = voice
        self.rate = rate
        self.volume = volume
        self._queue = queue.Queue(maxsize=1)
        self._ready = threading.Event()
        self._startup_error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            self._thread.join()
            raise RuntimeError("Could not initialize text-to-speech.") from self._startup_error

    def text_to_audio(self, text: str):
        """Queue text without blocking video inference; replace stale queued text."""
        try:
            self._queue.put_nowait(text)
            return
        except queue.Full:
            pass

        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass

    def stop(self):
        """Finish the current utterance and stop the worker cleanly."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(None)
        self._thread.join()

    def _run(self):
        engine = None
        try:
            # Initialize pyttsx3/SAPI5 here so all engine calls stay on this thread.
            engine = pyttsx3.init()
            if self.voice:
                engine.setProperty("voice", self.voice)
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
        except Exception as error:
            self._startup_error = error
            self._ready.set()
            return

        self._ready.set()
        try:
            while True:
                text = self._queue.get()
                if text is None:
                    break
                print(f"Signer: {text}")
                engine.say(text)
                engine.runAndWait()
        finally:
            engine.stop()


print("Classifier with audio started")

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

speaker = None
prev_time = time.time()

try:
    if not capture.isOpened():
        raise RuntimeError("Could not open the webcam.")

    speaker = TextToAudio(voice=None, rate=200, volume=1.0)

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

                if time.time() - prev_time >= 2:
                    speaker.text_to_audio(predicted_sign)
                    prev_time = time.time()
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
    if speaker is not None:
        speaker.stop()
