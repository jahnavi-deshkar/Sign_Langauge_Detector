import pickle
import queue
import subprocess
import sys
import threading

import cv2
import mediapipe as mp
import numpy as np
from features import extract_landmarks


MIN_CONFIDENCE = 0.55
STABLE_FRAMES = 3
HUD_HEIGHT = 112


class TextToAudio:
    """Speak sign changes on a dedicated worker thread, replacing stale queued text."""

    def __init__(self, voice=None, rate: int = 200, volume: float = 1.0):
        self.voice = voice
        self.rate = rate
        self.volume = volume
        self.last_spoken = None
        self._queue = queue.Queue(maxsize=1)
        self._ready = threading.Event()
        self._startup_error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            self._thread.join()
            raise RuntimeError("Could not initialize text-to-speech.") from self._startup_error

    def text_to_audio(self, text: str) -> bool:
        """Queue speech without waiting for the video loop or retaining stale signs."""
        try:
            self._queue.put_nowait(text)
            return True
        except queue.Full:
            pass

        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(text)
            return True
        except queue.Full:
            return False

    def stop(self):
        """Ask the worker to finish and exit; engine calls remain on its thread."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(None)
        self._thread.join()

    def _run(self):
        engine = None
        mac_speech_command = None
        try:
            if sys.platform == "darwin":
                mac_speech_command = ["/usr/bin/say", "-r", str(self.rate)]
                if self.voice:
                    mac_speech_command.extend(["-v", self.voice])
            else:
                import pyttsx3

                # Initialize SAPI5/COM here so every engine call stays on this thread.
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
                if mac_speech_command is not None:
                    try:
                        subprocess.run([*mac_speech_command, text], check=True)
                    except (OSError, subprocess.CalledProcessError) as error:
                        print(f"Could not speak sign: {error}")
                        continue
                else:
                    engine.say(text)
                    engine.runAndWait()
                self.last_spoken = text
        finally:
            if engine is not None:
                engine.stop()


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


print("Classifier with audio started")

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

speaker = None
candidate_sign = None
candidate_frames = 0
announced_sign = None

try:
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam 0. Check camera permissions and availability.")

    speaker = TextToAudio(voice=None, rate=200, volume=1.0)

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
            is_confident = confidence is None or confidence >= MIN_CONFIDENCE
            if not is_confident:
                sign = "Uncertain"
                candidate_sign = None
                candidate_frames = 0
            else:
                if sign == candidate_sign:
                    candidate_frames += 1
                else:
                    candidate_sign = sign
                    candidate_frames = 1

                if candidate_frames >= STABLE_FRAMES and sign != announced_sign:
                    speaker.text_to_audio(sign)
                    announced_sign = sign

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 80), 2)
            draw_sign_badge(frame, box, sign, confidence)
        else:
            # A later re-entry of the same sign is treated as a new sign event.
            candidate_sign = None
            candidate_frames = 0
            announced_sign = None

        last_spoken = speaker.last_spoken or "None"
        draw_hud(frame, sign, confidence, last_spoken)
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
