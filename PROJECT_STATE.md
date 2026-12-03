# PROJECT_STATE.md

> **Last Updated:** 2026-12-03
> **Repo:** `Sign_Langauge_Detector` (`https://github.com/jahnavi-deshkar/Sign_Langauge_Detector.git`)
> **Branch:** `main` (head commit `e3cc942` — `Save clean frames in img collect.py and document class 7 diagnostic`; local branch is five commits ahead of `origin/main`)

---

## 1. Project Overview
Real-time sign language hand-gesture detector written in Python, derived from [Handy](https://github.com/sdwyersec/Handy-Sign-Language-Detection) (MIT License).
- **Input:** Live webcam feed via OpenCV (`cv2.VideoCapture(0)`).
- **Hand Tracking:** MediaPipe Hands (21 hand landmarks).
- **Classifier:** scikit-learn `RandomForestClassifier` trained on 10 sign classes (`0`–`9`).
- **Output:** Live hand skeleton and padded bounding box, high-contrast sign/confidence HUD with safe `q`/Esc exit (`classifier.py`), plus stable sign-change speech and last-spoken HUD via a dedicated asynchronous `pyttsx3` worker (`classifier_w_audio_output.py`).

---

## 2. Repository Layout & File Roles

| Path | Role | Notes |
| :--- | :--- | :--- |
| `Initialisation.py` | Camera sanity check | Opens `cv2.VideoCapture(0, cv2.CAP_DSHOW)` and displays `"Camera Test"` until `'q'` is pressed. |
| `img collect.py` | Dataset capture | Collects 150 new samples per class per run after a 3-second prep, saves clean frames before drawing display overlays, uses unique numeric filenames to preserve existing images, and handles camera/frame/quit cleanup safely. |
| `features.py` | Landmark feature helper | `extract_landmarks(hand_landmarks)` returns 42 wrist-relative `(lm.x - x0, lm.y - y0)` coordinates; now used by extraction and both inference scripts. |
| `landmarks.py` | Feature extraction | Scans sorted class directories and image files with `Hands(static_image_mode=True, min_detection_confidence=0.5)`, skips unreadable/non-image files, extracts wrist-relative features for a single detected hand, and writes `data.pickle` with per-class/total counts. |
| `train.py` | Model training | Loads `data.pickle` with a context manager, performs an 80/20 stratified split with `random_state=42`, fits `RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42)`, reports accuracy/feature size, and writes `model.p`. |
| `classifier.py` | Live video inference | Uses wrist-relative 42-value features and probability confidence; draws the hand skeleton, padded/clamped box, high-contrast badge and HUD; opens DirectShow with fallback, handles exits, and releases resources in `finally`. |
| `classifier_w_audio_output.py` | Live inference + TTS | Same visual output and wrist-relative features; speaks once per high-confidence sign change after three stable frames (or after hand re-entry), without repeating an unchanged sign. A latest-only queue feeds the thread-affine SAPI5 worker. |
| `requirements.txt` | Pinned dependencies | Pins target CPython 3.10/3.11 on Windows; retain `mediapipe==0.10.11`, `scikit-learn==1.2.0`, `opencv-contrib-python==4.7.0.72`, `numpy==1.24.2`, `pyttsx3==2.90`, `gTTS==2.3.1`, and `pywin32==306`. Removed duplicate `opencv-python`/`pypiwin32` entries and unnecessary `pickle4`. |
| `data/` | Raw image dataset | 10 folders (`0`–`9`), **200 `.jpg` files each** (2,000 images total); ignored by `.gitignore` because it is large local data. |
| `data.pickle` | Serialized features | `742,786` bytes; dict `{"data": [...], "labels": [...]}` with **1,919 samples × 42 wrist-relative features**; ignored by `.gitignore` as a generated artifact. |
| `model.p` | Trained model artifact | `1,789,622` bytes; dict `{"model": RandomForestClassifier, "classes": ..., "feature_size": 42}` trained on wrist-relative features; ignored by `.gitignore` as a generated artifact. |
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

- **Total:** 2,000 `.jpg` images → 1,919 extracted feature vectors (42 wrist-relative values: `(x - x0, y - y0)` for 21 landmarks).

---

## 4. Environment & Git Status

- **OS:** Windows (`C:\Users\Administrator\Desktop\GitHub\Sign_Langauge_Detector`).
- **System Python:** `3.12.9`.
- **Virtual Environment (`venv/`):** Rebuilt with CPython `3.11.9`; dependencies from `requirements.txt` are installed, including `scikit-learn==1.2.0`. The system Python 3.12.9 remains available for other work.
- **Git Working Tree:**
  - Baseline at `e3cc942` was clean; `main` is five local commits ahead of `origin/main`.
  - Current Step 5 changes modify `classifier.py`, `classifier_w_audio_output.py`, and `PROJECT_STATE.md`.
  - `.gitignore` excludes Python caches/bytecode, `venv/` and `.venv/`, the duplicate `Handy-Sign-Language-Detection-main/` folder, `data/`, `data.pickle`, `model.p`, and common test/type/lint caches.
  - Ignore rules do not remove local files or affect paths already committed; these ignored artifacts were not committed at `e3cc942`.

---

## 5. Known Bugs, Technical Debt & Gotchas

1. **Feature scale/rotation invariance:**
   - Features are wrist-relative but not scale- or rotation-normalized. Wrist subtraction removes translation dependence while retaining hand size/shape information; additional normalization should be evaluated as a separate model change.
2. **Class `7` (`"i/i'm"`) detection yield:**
   - Read-only inspection of the 200 existing `data/7/*.jpg` images with static MediaPipe Hands at confidence 0.5 found 122 single-hand detections, 78 images with no hands detected, 0 multiple-hand detections, and 0 unreadable files.
   - This isolates the missed samples to no-detection cases; visual review is still needed to determine whether framing, occlusion, pose, overlays, or another image characteristic is responsible. Existing images were not changed.
3. **Real-time output behavior:**
   - Both classifiers use a 0.55 minimum confidence display/speech threshold. The audio detector waits for three consecutive high-confidence frames and speaks on stable sign changes; it does not repeat an unchanged sign. Random Forest confidence is used as a practical threshold, not a calibrated probability guarantee.
   - Speech runs on its own SAPI5 worker thread. If it is already speaking, the one-slot queue replaces stale pending text with the newest sign.
4. **Historical landmark overlays:**
   - The earlier collector saved landmark drawings into existing images. The collector now saves the clean frame before drawing on its display copy, but existing dataset images remain as they were.
5. **Repository hygiene:**
   - `.gitignore` now hides the duplicate folder `Handy-Sign-Language-Detection-main/`, local environments, Python caches, and large local dataset/model artifacts from normal untracked-file listings. The duplicate still occupies disk space and can be deleted later if desired.

---

## 6. Recommended Next Steps (Priority Order)
1. **Clean up repo & git hygiene:** `.gitignore` is in place and baseline source files are committed. Decide whether to delete the redundant duplicate directory from disk and how dataset/model artifacts should be distributed (for example, Git LFS or separate storage).
2. **Fix local Python environment:** Complete. `venv/` uses Python 3.11.9, dependencies are installed, and the webcam sanity check passed.
3. **Fix live inference loops & TTS:** Complete in the working tree; both classifiers have camera/frame guards, safe exits, bounded overlays, cleanup, and asynchronous TTS where applicable.
4. **Standardize wrist-relative features:** Complete in the working tree. Extraction and both classifiers use the same 42-value helper; `data.pickle` and `model.p` were regenerated. Latest observed extraction: 1,919 samples (class 7: 122/200); test accuracy: 99.48% on 384 held-out samples. Scale/rotation normalization remains a possible later experiment.
5. **Fix `img collect.py`:** Complete in the working tree. It saves clean frames, validates camera/frame reads in both loops, supports `q`/Esc, preserves existing images with unique filenames, and cleans up resources in `finally`.
6. **Deliver real-time visual/audio output:** Complete in the working tree. Run `.\venv\Scripts\python.exe .\classifier_w_audio_output.py` from the repository root. The detector shows the sign/confidence/last-spoken HUD and speaks after three consecutive high-confidence frames when the sign changes; it does not repeat a held sign, and speaking can recur after hand loss/re-entry.
7. **Investigate class 7 no-detection images (next step):** Visually review the 78 existing images with no hand detected to identify likely framing/pose/occlusion issues before deciding whether to collect replacements.
