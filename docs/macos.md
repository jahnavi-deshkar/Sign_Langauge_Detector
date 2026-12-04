# Set up Sign Language Detector on a MacBook Air M5

This guide uses native Apple Silicon Python 3.11. The Mac requirements use MediaPipe 0.10.9 for the existing Hands API and scikit-learn 1.2.0 for compatibility with project models trained on Windows. The audio detector uses the built-in macOS speech command.

## 1. Open the project in Terminal

Put a copy of this repository containing `requirements-macos.txt` on your Mac. In Terminal, change to the repository root, where `classifier.py` is located. Type `cd `, drag the project folder into Terminal, and press Return if you need to enter the path.

```sh
uname -m
```

The output should be `arm64`. If it says `x86_64`, open a native Terminal session with Rosetta disabled before installing.

## 2. Install local uv, Python, and dependencies

Run this block from the repository root. It installs uv in `.uv/bin/`, the managed Python in `.uv/python/`, the download cache in `.uv/cache/`, and packages in `venv/`. The settings apply inside the block. The install needs no administrator access, Homebrew, global Python packages, or shell-profile edits. uv resolves dependencies and installs binary wheels.

```sh
(
  set -e
  set -o pipefail
  if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ] || [ ! -f requirements-macos.txt ]; then
    echo 'Run this from the repository root in a native Apple Silicon Mac terminal.' >&2
    exit 1
  fi

  export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python"
  export UV_CACHE_DIR="$PWD/.uv/cache"
  uv_local="$PWD/.uv/bin/uv"

  if [ ! -x "$uv_local" ]; then
    curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.uv/bin" sh
  fi
  "$uv_local" --no-config python install --no-bin 3.11
  python_local="$("$uv_local" --no-config python find --system --managed-python 3.11)"

  if [ ! -e venv ] && [ ! -L venv ]; then
    "$uv_local" --no-config venv --python "$python_local" venv
  fi

  if [ ! -x venv/bin/python ] || ! ./venv/bin/python -c 'import platform, sys; from pathlib import Path; assert sys.version_info[:2] == (3, 11) and platform.machine() == "arm64" and Path(sys.base_prefix).resolve().is_relative_to(Path(".uv/python").resolve())'; then
    echo 'Move the existing venv out of this folder, then rerun this block.' >&2
    exit 1
  fi

  "$uv_local" --no-config pip install --python ./venv/bin/python \
    --default-index https://pypi.org/simple --only-binary :all: -r requirements-macos.txt
  "$uv_local" --no-config pip check --python ./venv/bin/python
)
```

The block can be rerun to finish a partial install. For a fresh environment in an existing checkout, move `venv/` out of the repository before rerunning it. Keep `data/` and any existing model artifacts in place. Both `.uv/` and `venv/` are ignored by Git.

### Replace the earlier MediaPipe 0.10.11 build

If an earlier install reported a platform mismatch or missing JAX and PyTorch dependencies for MediaPipe 0.10.11, keep `.uv/` and `venv/` and update `requirements-macos.txt`. It now pins the [published MediaPipe 0.10.9 CPython 3.11 universal2 wheel](https://pypi.org/project/mediapipe/0.10.9/#files) and its SHA-256 digest. From the repository root, run:

```sh
UV_CACHE_DIR="$PWD/.uv/cache" ./.uv/bin/uv --no-config pip install \
  --python ./venv/bin/python --default-index https://pypi.org/simple \
  --only-binary :all: -r requirements-macos.txt &&
./.uv/bin/uv --no-config pip check --python ./venv/bin/python
```

The setup and retry both call `./.uv/bin/uv` directly, so an installer warning about another uv on your `PATH` can be ignored.

See the [uv installer options](https://docs.astral.sh/uv/configuration/installer/) and [uv storage documentation](https://docs.astral.sh/uv/reference/storage/) for how the local paths are configured.

## 3. Verify Python, packages, and camera access

```sh
./venv/bin/python - <<'PY'
import platform
import sys
from pathlib import Path

import cv2
import mediapipe
import numpy
import sklearn

assert platform.machine() == "arm64"
assert sys.version_info[:2] == (3, 11)
assert Path(sys.base_prefix).resolve().is_relative_to(Path(".uv/python").resolve())
with mediapipe.solutions.hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
    hands.process(numpy.zeros((240, 320, 3), dtype=numpy.uint8))
print(f"Hands OK | MediaPipe {mediapipe.__version__} | {platform.machine()} | {sys.base_prefix}")
PY
```

After the test prints `Hands OK`, compile the scripts and open the camera preview.

```sh
./venv/bin/python -m compileall -q -l .
./venv/bin/python Initialisation.py
```

The preview does not require `model.p`. Allow camera access when prompted and press **q** in the preview to quit. If the camera fails to open, check **System Settings → Privacy & Security → Camera** for the app hosting your terminal, then close and reopen it after granting access. See [Apple's camera permissions guide](https://support.apple.com/guide/mac-help/control-access-to-the-camera-on-mac-mchlf6d108da/mac).

## 4. Supply a model and run the detector

Copy a trusted, compatible `model.p` into the repository root. A Windows-trained model can be used if it was built with scikit-learn 1.2.0, the current 42 wrist-relative features, and the [class mapping](../README.md#recognized-signs). The repository does not include the model or labeled images.

If you have the dataset, put the labeled images under `data/0` through `data/9`. If you need to record images, run `./venv/bin/python "img collect.py"`. With the labeled dataset in place, run the following to generate `data.pickle` and `model.p`. These commands replace any existing files with those names.

```sh
./venv/bin/python landmarks.py
./venv/bin/python train.py
```

Run either detector from the repository root. Each command uses the local environment directly.

```sh
# Visual and spoken output
./venv/bin/python classifier_w_audio_output.py

# Visual output only
./venv/bin/python classifier.py
```

Press **q** or **Esc** to exit either detector. If you see a recognized sign but hear no speech, run `/usr/bin/say 'Hello'` to check your Mac's selected audio output and volume.
