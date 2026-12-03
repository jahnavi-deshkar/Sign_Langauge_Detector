# PROJECT_STATE.md

> **Last Updated:** 2026-12-03
> **Repo:** `Sign_Langauge_Detector` (`https://github.com/jahnavi-deshkar/Sign_Langauge_Detector.git`)
> **Branch:** `main` (head commit `b879871` — `Initial Commit n Base Structure`; local branch is one commit ahead of `origin/main`)

---

## 1. Project Overview
Real-time sign language hand-gesture detector written in Python, derived from [Handy](https://github.com/sdwyersec/Handy-Sign-Language-Detection) (MIT License).
- **Input:** Live webcam feed via OpenCV (`cv2.VideoCapture(0)`).
- **Hand Tracking:** MediaPipe Hands (21 hand landmarks).
- **Classifier:** scikit-learn `RandomForestClassifier` trained on 10 sign classes (`0`–`9`).
- **Output:** Live bounding box + predicted sign label overlay (`classifier.py`), plus optional offline text-to-speech via `pyttsx3` (`classifier_w_audio_output.py`).

---

## 2. Repository Layout & File Roles

| Path | Role | Notes |
| :--- | :--- | :--- |
| `Initialisation.py` | Camera sanity check | Opens `cv2.VideoCapture(0, cv2.CAP_DSHOW)` and displays `"Camera Test"` until `'q'` is pressed. |
| `img collect.py` | Dataset capture | Captures webcam frames for `NUM_CLASSES = 10`, `SAMPLES_PER_CLASS = 150`, `PREP_TIME = 3`s into `./data/<class_id>/`. |
| `features.py` | Landmark helper (unused) | Defines `extract_landmarks(hand_landmarks)` returning wrist-normalized `(lm.x - x0, lm.y - y0)` coordinates (42 floats). |
| `landmarks.py` | Feature extraction | Scans `./data/<dir_>` with `Hands(static_image_mode=True, min_detection_confidence=0.5)`, extracts raw `(x, y)` coordinates (42 floats) when 1 hand is detected, and writes `data.pickle`. |
| `train.py` | Model training | Loads `data.pickle`, performs 80/20 stratified split (`np.random.seed(42)`), fits `RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42)`, prints test accuracy, and writes `model.p`. |
| `classifier.py` | Live video inference | Runs webcam inference (`min_detection_confidence=0.9`, `min_tracking_confidence=0.9`), draws landmarks/bbox/label in `"Handy"` window. |
| `classifier_w_audio_output.py` | Live inference + TTS | Same loop as `classifier.py` plus `TextToAudio` (`pyttsx3`) speaking every `>= 2` seconds. |
| `requirements.txt` | Pinned dependencies | Pins target CPython 3.10/3.11 on Windows; retain `mediapipe==0.10.11`, `scikit-learn==1.2.0`, `opencv-contrib-python==4.7.0.72`, `numpy==1.24.2`, `pyttsx3==2.90`, `gTTS==2.3.1`, and `pywin32==306`. Removed duplicate `opencv-python`/`pypiwin32` entries and unnecessary `pickle4`. |
| `data/` | Raw image dataset | 10 folders (`0`–`9`), **200 `.jpg` files each** (2,000 images total); ignored by `.gitignore` because it is large local data. |
| `data.pickle` | Serialized features | `742,786` bytes; dict `{"data": [...], "labels": [...]}` with **1,919 samples × 42 features**; ignored by `.gitignore` as a generated artifact. |
| `model.p` | Trained model artifact | `4,586,414` bytes; dict `{"model": RandomForestClassifier, "classes": ..., "feature_size": 42}`; ignored by `.gitignore` as a generated artifact. |
| `Images/` | README assets | `gif.gif`, `signs.png`. |
| `README.md`, `LICENSE` | Project docs/license | Tracked in git; currently modified locally to reflect the `Handy` upstream attribution. |
| `venv/` | Broken virtual env | Local-only and ignored by `.gitignore`; `pyvenv.cfg` points to `C:\Users\Advaet\AppData\Local\Programs\Python\Python39\python.exe` (does not exist on current machine). |
| `Handy-Sign-Language-Detection-main/` | Duplicate copy | Local-only and ignored by `.gitignore`; contains byte-for-byte copies of the root project files plus duplicated `data/`, `Images/`, `venv/`, and `__pycache__/`. |

---

## 3. Class Mapping & Dataset Counts

| Class ID | Sign Label | Raw Images (`data/`) | Extracted Samples (`data.pickle`) |
| :---: | :--- | :---: | :---: |
| `0` | `"hello"` | 200 | 200 |
| `1` | `"i love you"` | 200 | 200 |
| `2` | `"yes"` | 200 | 199 |
| `3` | `"good"` | 200 | 199 |
| `4` | `"bad"` | 200 | 200 |
| `5` | `"okay"` | 200 | 200 |
| `6` | `"you"` | 200 | 200 |
| `7` | `"i/i'm"` | 200 | **122** |
| `8` | `"why"` | 200 | 200 |
| `9` | `"no"` | 200 | 199 |

- **Total:** 2,000 `.jpg` images → 1,919 extracted feature vectors (42 features each: raw `x, y` for 21 landmarks).

---

## 4. Environment & Git Status

- **OS:** Windows (`C:\Users\Administrator\Desktop\GitHub\Sign_Langauge_Detector`).
- **System Python:** `3.12.9`.
- **Virtual Environment (`venv/`):** Broken on this machine (`venv/pyvenv.cfg` references Python `3.9.13` under `C:\Users\Advaet\...`). Recreate it with CPython 3.11 x64 to retain wheel availability for the pinned MediaPipe, NumPy, SciPy, and scikit-learn versions. The installed system Python 3.12.9 remains available for other work.
- **Git Working Tree:**
  - Baseline at `b879871` was clean; `main` is one local commit ahead of `origin/main`.
  - This environment-setup step modifies `requirements.txt` and `PROJECT_STATE.md`; all other tracked and untracked paths remain unchanged.
  - `.gitignore` excludes Python caches/bytecode, `venv/` and `.venv/`, the duplicate `Handy-Sign-Language-Detection-main/` folder, `data/`, `data.pickle`, `model.p`, and common test/type/lint caches.
  - Ignore rules do not remove local files or affect paths already committed; these ignored artifacts were not committed at `b879871`.

---

## 5. Known Bugs, Technical Debt & Gotchas

1. **Unused `extract_landmarks` (`features.py`):**
   - `landmarks.py`, `classifier.py`, and `classifier_w_audio_output.py` all import `extract_landmarks` from `features.py`, but none call it.
   - All three still use raw absolute `(x, y)` coordinates (`0..1` frame-relative) instead of wrist-normalized coordinates, making inference sensitive to hand position in the camera frame.
   - Switching to `extract_landmarks` requires regenerating `data.pickle` and retraining `model.p` so train/inference features match.
2. **Bugs in `classifier_w_audio_output.py`:**
   - `TextToAudio.text_to_audio(self, text: str)` prints global `predicted_sign` instead of `text`.
   - Re-instantiates `TextToAudio("com.apple.speech.synthesis.voice.Alex", 200, 1.0)` inside the `while True` loop every `>= 2` seconds using a macOS voice ID on Windows.
   - `self.engine.runAndWait()` blocks the OpenCV video loop while speaking.
3. **Missing frame & exit guards in both classifiers (`classifier.py`, `classifier_w_audio_output.py`):**
   - `ret, frame = capture.read()` does not check `if not ret:`, which will crash on `frame.shape` if the webcam fails to return a frame.
   - `cv2.waitKey(1)` result is ignored — there is no `'q'` / `Esc` key check to exit the `while True` loop cleanly.
4. **Landmarks baked into saved training images (`img collect.py`):**
   - `mp_drawing.draw_landmarks(...)` mutates `frame` *before* `cv2.imwrite(img_path, frame)`, baking MediaPipe skeleton drawings into the saved `.jpg` files.
5. **Low extraction yield on class `7` (`"i/i'm"`):**
   - Only 122 of 200 images yielded a single-hand detection in `landmarks.py`.
6. **Repository hygiene:**
   - `.gitignore` now hides the duplicate folder `Handy-Sign-Language-Detection-main/`, local environments, Python caches, and large local dataset/model artifacts from normal untracked-file listings. The duplicate still occupies disk space and can be deleted later if desired.

---

## 6. Recommended Next Steps (Priority Order)
1. **Clean up repo & git hygiene:** `.gitignore` is in place. Decide whether to delete the redundant duplicate directory from disk, decide how dataset/model artifacts should be distributed (for example, Git LFS or separate storage), and commit the intended baseline source files.
2. **Fix local Python environment:** Install/use CPython 3.11 x64 alongside system Python 3.12.9, replace the broken local `venv`, install the cleaned pins from `requirements.txt`, verify imports, and run `Initialisation.py` to check webcam access. Keep scikit-learn at 1.2.0 when first checking whether `model.p` loads.
3. **Fix classifier loop & TTS bugs:** Add `if not ret:` and `'q'` quit handling to `classifier.py` and `classifier_w_audio_output.py`; instantiate `TextToAudio` once outside the loop with a valid Windows/cross-platform voice (or `voice=None`) and non-blocking speech.
4. **Standardize feature extraction:** Either wire `features.extract_landmarks` consistently across `landmarks.py`, `classifier.py`, and `classifier_w_audio_output.py` (then regenerate `data.pickle` and retrain `model.p`), or remove the dead imports.
5. **Fix `img collect.py`:** Save the raw `frame` before calling `mp_drawing.draw_landmarks(...)` for display.
