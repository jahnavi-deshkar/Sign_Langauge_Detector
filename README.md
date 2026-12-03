# Sign Language Detector

A Windows webcam application that recognizes a small set of hand signs in real time. It uses MediaPipe Hands to track one hand, a scikit-learn Random Forest to classify the pose, and optionally `pyttsx3` to speak recognized signs.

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
- The audio version speaks a sign after it remains above the 55% confidence threshold for three consecutive frames.
- Speech is triggered when the stabilized sign changes. It does not repeat a sign while it is held, and it can speak again after the hand leaves and re-enters.
- Press **q** or **Esc** in the detector window to quit.

## Requirements

- Windows with a working webcam and microphone/speakers for audio output.
- Python 3.11 (the project environment was set up with Python 3.11.9).
- The project dependencies listed in [`requirements.txt`](requirements.txt).

## Setup

Open PowerShell in the repository folder and create the virtual environment:

```powershell
py -3.11 -m venv .\venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

The detector needs a compatible `model.p` in the repository root. The dataset (`data/`), generated features (`data.pickle`), and model (`model.p`) are intentionally excluded from Git because they are local/large artifacts. A fresh clone therefore needs a compatible model file supplied separately. To rebuild it, put the labeled images in `data/0` through `data/9`, then run:

```powershell
.\venv\Scripts\python.exe .\landmarks.py
.\venv\Scripts\python.exe .\train.py
```

The current feature format is 42 wrist-relative values: `(x - x0, y - y0)` for each of MediaPipe's 21 hand landmarks. The inference scripts, feature extraction, and trained model must use the same feature format.

## Run

For the audio detector, double-click [`Run Sign Language Detector.bat`](Run%20Sign%20Language%20Detector.bat) in the repository folder. Or launch it from PowerShell:

```powershell
.\venv\Scripts\python.exe .\classifier_w_audio_output.py
```

To run the silent visual detector instead:

```powershell
.\venv\Scripts\python.exe .\classifier.py
```

Both versions open the webcam and display predictions in the `Handy` window. They use the wrist-relative feature helper and expect `model.p` to have been trained with that format.

## Collect images and retrain

To collect additional images interactively, run:

```powershell
.\venv\Scripts\python.exe ".\img collect.py"
```

The collector adds 150 new samples per class per run using unused numeric filenames, so it does not overwrite existing images. Follow the on-screen prompt to show the requested sign; press **q** or **Esc** to stop. Then regenerate features and train a new model with the commands above.

Current local dataset reference: 200 images per class (2,000 total). MediaPipe currently extracts 1,919 feature vectors; class 7 yields 122 of 200. The latest training run reported 99.48% accuracy on its 384-sample held-out split. This is a result on this dataset split, not a guarantee of accuracy in other conditions.

## Project files

| File | Purpose |
|---|---|
| `classifier_w_audio_output.py` | Main live detector with visual output and speech |
| `classifier.py` | Live detector with visual output only |
| `features.py` | Shared wrist-relative landmark feature extraction |
| `img collect.py` | Interactive webcam image collection |
| `landmarks.py` | Extracts hand features from labeled images into `data.pickle` |
| `train.py` | Trains the Random Forest and saves `model.p` |
| `Initialisation.py` | Simple webcam check |
| `Run Sign Language Detector.bat` | Windows double-click launcher for the audio detector |

## Credits and license

This project is derived from [Handy — Hand Sign Language Detection](https://github.com/sdwyersec/Handy-Sign-Language-Detection) by Simon Dwyer. It is distributed under the MIT License; see [`LICENSE`](LICENSE).
