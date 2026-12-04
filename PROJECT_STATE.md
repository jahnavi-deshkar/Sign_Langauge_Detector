# Project state

## Scope and layout

Sign Language Detector is a webcam application for 10 trained hand poses. It targets Windows and Apple Silicon macOS. Use [README.md](README.md) for setup and the class mapping, [docs/macos.md](docs/macos.md) for the Mac installation, and [AGENTS.md](AGENTS.md) for contributor instructions.

| Path | Responsibility |
|---|---|
| `Initialisation.py` | Camera sanity check. Uses DirectShow on Windows and the OpenCV default on macOS. Press `q` to exit. |
| `img collect.py` | Saves up to 150 new eligible frames per class after a countdown. Saves clean frames with unused numeric filenames and draws overlays on a display copy. |
| `landmarks.py` | Reads labeled images, runs static MediaPipe hand detection, and saves samples with exactly one detected hand to `data.pickle`. Reports sample counts by class. |
| `features.py` | Converts 21 MediaPipe landmarks to 42 ordered wrist-relative values. Extraction and both classifiers use this helper. |
| `train.py` | Fits a 300-tree Random Forest with a stratified 80/20 split and seed 42. Reports held-out accuracy and writes `model.p`. |
| `classifier.py` | Displays the live hand skeleton, bounding box, predicted sign, and confidence. |
| `classifier_w_audio_output.py` | Adds spoken sign changes and the last-spoken label. The speech worker uses `pyttsx3` and SAPI5 on Windows or `/usr/bin/say` on macOS. A one-slot queue keeps the newest pending sign. |
| `Run Sign Language Detector.bat` | Changes to the repository directory and launches the audio detector with the project virtual environment. |
| `requirements.txt` | Pinned dependencies for the Windows Python environment. |
| `requirements-macos.txt` | Pinned dependencies for native Apple Silicon Python 3.11. |
| `Images/` | Tracked documentation assets from the upstream Handy project. |

## Data and model contracts

| Artifact | Contract |
|---|---|
| `data/0` through `data/9` | Class-labeled images. Extraction accepts JPEG and PNG files. The collector appends numbered JPEGs. |
| `data.pickle` | Pickled dictionary with `data` and `labels`. Each sample is 21 ordered `(x - x0, y - y0)` pairs relative to the wrist, including the wrist's zero pair. Labels are class folder names. |
| `model.p` | Pickled dictionary containing the estimator under `model`. Current training also writes `classes` and `feature_size`. Use a model trained on these wrist-relative features with the documented class mapping and pinned scikit-learn version. |

An older model trained on absolute landmark coordinates can also accept 42 values. The input width alone cannot establish compatibility. Use trusted model and feature artifacts because loading a pickle can execute code.

The training, extraction, collection, and Python inference scripts resolve local artifacts from the current working directory. Run them from the repository root. Git ignores the dataset, generated pickles, virtual environments, Python caches, the macOS `.uv/` directory, and the optional local duplicate of the upstream project.

## Historical dataset baseline

These counts came from a previous local run. A fresh checkout requires the dataset and model separately.

| Class | Images | Extracted samples |
|---:|---:|---:|
| 0 | 200 | 200 |
| 1 | 200 | 200 |
| 2 | 200 | 199 |
| 3 | 200 | 199 |
| 4 | 200 | 200 |
| 5 | 200 | 200 |
| 6 | 200 | 200 |
| 7 | 200 | 122 |
| 8 | 200 | 200 |
| 9 | 200 | 199 |
| **Total** | **2,000** | **1,919** |

The reported accuracy was 99.48% on 384 held-out samples from that run. The split was stratified by class at the image level. Accuracy on independently recorded sessions or new signers remains unmeasured.

## Audit findings

- **Class 7 detection.** A previous diagnostic found 122 single-hand detections, 78 no-hand detections, zero multiple-hand detections, and zero unreadable images. The cause of the 78 misses remains unverified. Review the existing images when they are available before deciding whether to collect additional samples.
- **Feature sensitivity.** Wrist-relative coordinates remove translation. Variations in hand scale and rotation still affect the inputs. Any normalization experiment requires coordinated extraction, training, and inference changes.
- **Live stability.** The classifiers show `Uncertain` below 55% confidence. The audio version requires three consecutive confident frames and suppresses repeats while the same sign is held. Losing the hand resets that suppression. The confidence here is a Random Forest score used for thresholding.
- **Collector behavior.** Live detection is configured for up to one hand, so it can accept a frame with two hands in view if MediaPipe reports one. Show one clear hand and run a single collector per dataset. Concurrent runs can select the same output filename. Some older images may contain landmark overlays from a previous collector.
- **Validation coverage.** The repo has no automated test suite. Offline checks cover syntax, environment setup, and the feature contract. Verifying the camera and speech requires hardware on the target platform, and testing recognition also requires a compatible model.
