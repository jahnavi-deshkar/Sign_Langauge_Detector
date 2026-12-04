# Sign Language Detector

A webcam application for Windows and Apple Silicon macOS that recognizes a small set of hand signs in real time. It uses MediaPipe Hands to track one hand and a scikit-learn Random Forest to classify the pose. The audio detector speaks recognized signs using Windows speech synthesis or macOS `say`.

<p align="center">
  <img src="Images/gif.gif" alt="Demo of the Handy sign detector" width="550">
</p>

## Recognized signs

| Class | Sign |
|---:|---|
| 0 | Hello |
| 1 | I love you |
| 2 | Yes |
| 3 | Good |
| 4 | Bad |
| 5 | Okay |
| 6 | You |
| 7 | I / I'm |
| 8 | Why |
| 9 | No |

The detector classifies hand poses from these trained classes. It is not a general sign-language translator and does not interpret sequences or sentences.

## Live detector features

- Shows a traced 21-point hand skeleton, padded bounding box, predicted sign, and Random Forest confidence.
- The audio version speaks a sign after three consecutive frames at or above 55% confidence.
- Speech is triggered when the stabilized sign changes. It does not repeat a sign while it is held, and it can speak again after the hand leaves and re-enters.
- Press **q** or **Esc** in the detector window to quit.

## macOS setup

Follow the [MacBook Air M5 setup guide](docs/macos.md) to install native Python 3.11 and [`requirements-macos.txt`](requirements-macos.txt) with uv inside the repository, test the camera, and run the detectors.

## Windows setup

You need Windows, a working webcam, and Python 3.11. The project virtual environment was set up with Python 3.11.9. Open PowerShell in the repository folder and create the virtual environment:

```powershell
py -3.11 -m venv .\venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

The detector needs a compatible `model.p` in the repository root. A fresh clone comes without the local dataset (`data/`), extracted features (`data.pickle`), or model. Supply a trusted model trained with the current wrist-relative features and class mapping, or put labeled images in `data/0` through `data/9` and run:

```powershell
.\venv\Scripts\python.exe .\landmarks.py
.\venv\Scripts\python.exe .\train.py
```

The feature format is 42 wrist-relative values, with one `(x - x0, y - y0)` pair for each of MediaPipe's 21 hand landmarks. Feature extraction, training, and both inference scripts rely on this format. Use only trusted pickle files, since loading one can execute code.

## Run on Windows

For the audio detector, double-click [`Run Sign Language Detector.bat`](Run%20Sign%20Language%20Detector.bat) in the repository folder. Or launch it from PowerShell:

```powershell
.\venv\Scripts\python.exe .\classifier_w_audio_output.py
```

To run the silent visual detector instead:

```powershell
.\venv\Scripts\python.exe .\classifier.py
```

Both versions open the webcam and display predictions in the `Handy` window. They use the wrist-relative feature helper and expect `model.p` to have been trained with that format.

## Collect images and retrain on Windows

To collect additional images interactively, run:

```powershell
.\venv\Scripts\python.exe ".\img collect.py"
```

The collector adds up to 150 new samples per class per run with unused numeric filenames. Run one collector at a time against the dataset. Follow the on-screen prompt to show the requested sign and press **q** or **Esc** to stop. When you want to train on the additional images, rerun `landmarks.py` and `train.py`. Those commands replace `data.pickle` and `model.p` by default.

A previous local run extracted 1,919 feature vectors from 2,000 images. Class 7 yielded 122 from 200 images. The model scored 99.48% on that run's 384-image held-out split. See [PROJECT_STATE.md](PROJECT_STATE.md#historical-dataset-baseline) for the per-class counts and evaluation limitations.

## Development checks

On Windows, run these commands from the repository root after installing `requirements.txt`. For the equivalent commands on an Apple Silicon Mac, see the [macOS verification steps](docs/macos.md#3-verify-python-packages-and-camera-access). The camera check there is a separate, interactive step.

```powershell
.\venv\Scripts\python.exe -m compileall -q -l .
.\venv\Scripts\python.exe -c "import cv2, mediapipe, numpy, sklearn, pyttsx3; assert callable(mediapipe.solutions.hands.Hands)"
.\venv\Scripts\python.exe -m pip check
```

See [PROJECT_STATE.md](PROJECT_STATE.md) for the source map, model format, and known limitations, and [AGENTS.md](AGENTS.md) for contributor guidance.

## Credits and license

This project is derived from [Handy — Hand Sign Language Detection](https://github.com/sdwyersec/Handy-Sign-Language-Detection) by Simon Dwyer. It is distributed under the MIT License; see [`LICENSE`](LICENSE).
