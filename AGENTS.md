# Sign Language Detector contributor guide

This repository is a webcam classifier for Windows and Apple Silicon macOS. The 10 trained hand poses are listed in [README.md](README.md). Read [PROJECT_STATE.md](PROJECT_STATE.md) for the code layout, artifact contracts, and known limitations.

## Before editing

- Run `git status --short --branch` and `git log -1 --oneline`. Check the current source when documentation or a handoff disagrees with it, and preserve existing user changes.
- Keep changes within the requested scope. Preserve the existing script names and root-level entry points, including the batch launcher and the quoted `img collect.py` path.
- Use `venv\Scripts\python.exe` on Windows and `venv/bin/python` on macOS. Follow the [Windows setup](README.md#windows-setup) or the [macOS setup guide](docs/macos.md) when dependencies are needed. Keep macOS uv binaries, managed Python, and uv caches under `.uv/`.

## Data and runtime contracts

- Preserve the class IDs `0` through `9` and their sign mappings. Keep `features.py` as the shared implementation of the 42-value feature vector: 21 ordered `(x - x0, y - y0)` pairs relative to the wrist. Any requested change to the feature representation requires coordinated changes to extraction, training, both classifiers, and the model artifact.
- Keep `data/`, `data.pickle`, `model.p`, `venv/`, and Python caches local. Preserve existing dataset images. The collector appends images under unused numeric filenames and saves frames before drawing overlays. Run only one collector against a dataset at a time.
- Regenerate the dataset features and model only when the task requires it. Use trusted pickle artifacts produced for this pipeline.
- Preserve camera cleanup and the `q`/Esc exit behavior in both classifiers and the collector. DirectShow is Windows-only. The standalone camera check exits with `q`.
- Keep speech on the worker thread, using `pyttsx3` on Windows and `/usr/bin/say` on macOS. Preserve the 55% threshold, three consecutive stable frames, suppression of held-sign repeats, and reset after hand loss unless the task changes that behavior.

## Verification

- Run the relevant offline checks from [README.md](README.md#development-checks). The live scripts open a webcam on execution or import, so run interactive checks only when the user directs them.
- Record what changed, what was verified, and any blockers to testing. Treat historical accuracy figures as results from their recorded dataset split.
