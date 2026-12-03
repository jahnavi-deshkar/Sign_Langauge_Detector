# PROJECT_STATE.md

> **Last Updated:** 2026-12-03
> **Repo:** `Sign_Langauge_Detector` (`https://github.com/jahnavi-deshkar/Sign_Langauge_Detector.git`)
> **Branch:** `main` (head commit `00977b6` — `Clean requirements.txt and sync PROJECT_STATE.md for Python 3.11 setup`; local branch is two commits ahead of `origin/main`)

---

## 1. Project Overview
Real-time sign language hand-gesture detector written in Python, derived from [Handy](https://github.com/sdwyersec/Handy-Sign-Language-Detection) (MIT License).
- **Input:** Live webcam feed via OpenCV (`cv2.VideoCapture(0)`).
- **Hand Tracking:** MediaPipe Hands (21 hand landmarks).
- **Classifier:** scikit-learn `RandomForestClassifier` trained on 10 sign classes (`0`–`9`).
- **Output:** Live bounding box + predicted sign label overlay with safe `q`/Esc exit (`classifier.py`), plus optional asynchronous text-to-speech via a dedicated `pyttsx3` worker (`classifier_w_audio_output.py`).

---

## 2. Repository Layout & File Roles

| Path | Role | Notes |
| :--- | :--- | :--- |
| `Initialisation.py` | Camera sanity check | Opens `cv2.VideoCapture(0, cv2.CAP_DSHOW)` and displays `"Camera Test"` until `'q'` is pressed. |
| `img collect.py` | Dataset capture | Captures webcam frames for `NUM_CLASSES = 10`, `SAMPLES_PER_CLASS = 150`, `PREP_TIME = 3`s into `./data/<class_id>/`. |
| `features.py` | Landmark helper (unused) | Defines `extract_landmarks(hand_landmarks)` returning wrist-normalized `(lm.x - x0, lm.y - y0)` coordinates (42 floats). |
| `landmarks.py` | Feature extraction | Scans `./data/<dir_>` with `Hands(static_image_mode=True, min_detection_confidence=0.5)`, extracts raw `(x, y)` coordinates (42 floats) when 1 hand is detected, and writes `data.pickle`. |
| `train.py` | Model training | Loads `data.pickle`, performs 80/20 stratified split (`np.random.seed(42)`), fits `RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42)`, prints test accuracy, and writes `model.p`. |
| `classifier.py` | Live video inference | Uses the raw 42 `(x, y)` features expected by `model.p`; checks camera/frame reads, clamps box and label to frame bounds, exits on `q`/Esc, and releases resources in `finally`. |
| `classifier_w_audio_output.py` | Live inference + TTS | Same guarded inference loop; shows a no-hand status and sends predictions to a latest-only TTS worker initialized on its own thread for SAPI5/COM affinity. |
| `requirements.txt` | Pinned dependencies | Pins target CPython 3.10/3.11 on Windows; retain `mediapipe==0.10.11`, `scikit-learn==1.2.0`, `opencv-contrib-python==4.7.0.72`, `numpy==1.24.2`, `pyttsx3==2.90`, `gTTS==2.3.1`, and `pywin32==306`. Removed duplicate `opencv-python`/`pypiwin32` entries and unnecessary `pickle4`. |
| `data/` | Raw image dataset | 10 folders (`0`–`9`), **200 `.jpg` files each** (2,000 images total); ignored by `.gitignore` because it is large local data. |
| `data.pickle` | Serialized features | `742,786` bytes; dict `{"data": [...], "labels": [...]}` with **1,919 samples × 42 features**; ignored by `.gitignore` as a generated artifact. |
| `model.p` | Trained model artifact | `4,586,414` bytes; dict `{"model": RandomForestClassifier, "classes": ..., "feature_size": 42}`; ignored by `.gitignore` as a generated artifact. |
| `Images/` | README assets | `gif.gif`, `signs.png`. |
| `README.md`, `LICENSE` | Project docs/license | Tracked in git; baseline files are committed. |
| `venv/` | Local virtual environment | Gitignored; rebuilt with Python 3.11.9 and the pinned dependencies, including scikit-learn 1.2.0. |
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
- **Virtual Environment (`venv/`):** Rebuilt with CPython `3.11.9`; dependencies from `requirements.txt` are installed, including `scikit-learn==1.2.0`. The system Python 3.12.9 remains available for other work.
- **Git Working Tree:**
  - Baseline at `00977b6` was clean; `main` is two local commits ahead of `origin/main`.
  - Current Step 2 changes modify `classifier.py`, `classifier_w_audio_output.py`, and `PROJECT_STATE.md`.
  - `.gitignore` excludes Python caches/bytecode, `venv/` and `.venv/`, the duplicate `Handy-Sign-Language-Detection-main/` folder, `data/`, `data.pickle`, `model.p`, and common test/type/lint caches.
  - Ignore rules do not remove local files or affect paths already committed; these ignored artifacts were not committed at `00977b6`.

---

## 5. Known Bugs, Technical Debt & Gotchas

1. **Unused `extract_landmarks` (`features.py`):**
   - `landmarks.py`, `classifier.py`, and `classifier_w_audio_output.py` all import `extract_landmarks` from `features.py`, but none call it.
   - All three still use raw absolute `(x, y)` coordinates (`0..1` frame-relative) instead of wrist-normalized coordinates, making inference sensitive to hand position in the camera frame.
   - Switching to `extract_landmarks` requires regenerating `data.pickle` and retraining `model.p` so train/inference features match.
2. **Landmarks baked into saved training images (`img collect.py`):**
   - `mp_drawing.draw_landmarks(...)` mutates `frame` *before* `cv2.imwrite(img_path, frame)`, baking MediaPipe skeleton drawings into the saved `.jpg` files.
3. **Low extraction yield on class `7` (`"i/i'm"`):**
   - Only 122 of 200 images yielded a single-hand detection in `landmarks.py`.
4. **Repository hygiene:**
   - `.gitignore` now hides the duplicate folder `Handy-Sign-Language-Detection-main/`, local environments, Python caches, and large local dataset/model artifacts from normal untracked-file listings. The duplicate still occupies disk space and can be deleted later if desired.

---

## 6. Recommended Next Steps (Priority Order)
1. **Clean up repo & git hygiene:** `.gitignore` is in place and the baseline source files are committed. Decide whether to delete the redundant duplicate directory from disk and how dataset/model artifacts should be distributed (for example, Git LFS or separate storage).
2. **Fix local Python environment:** Complete. `venv/` uses Python 3.11.9, pinned dependencies are installed, and the webcam sanity check passed. `model.p` uses scikit-learn 1.2.0 and 42 raw features.
3. **Fix live inference loops & TTS:** Complete in the working tree. Both scripts validate the camera and frames, clamp label boxes/text, exit on `q`/Esc, and clean up in `finally`; audio runs in a dedicated latest-only worker.
4. **Standardize feature extraction (next step):** Decide whether to use wrist-relative features consistently in extraction and inference; if selected, regenerate `data.pickle` and retrain `model.p`. Keep raw features until that coordinated change is made.
5. **Fix `img collect.py`:** Save the raw `frame` before calling `mp_drawing.draw_landmarks(...)` for display.
