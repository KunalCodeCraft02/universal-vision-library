# Installation

UVL's core package requires Python 3.11 or newer and Pydantic 2. Install only
the providers and tools needed for your workflow. Model weights and local
language-model servers are separate requirements; UVL does not download either
automatically.

## Core package

From a checkout:

```powershell
python -m pip install .
```

For development, use an editable install with the development dependencies:

```powershell
python -m pip install -e ".[dev]"
```

The core install includes no OpenCV, MediaPipe, PyTorch, or Ultralytics. A
core-only install can import UVL and use rule/model/recognition contracts, but
cannot open local camera, image, or video sources without optional provider
dependencies.

## Optional perception providers

For MediaPipe Tasks and OpenCV-backed camera/image/video sources:

```powershell
python -m pip install ".[perception]"
```

Install Holistic support separately with `python -m pip install ".[holistic]"`.
For Ultralytics, use the isolated environment and licensing guidance in
[the provider guide](ultralytics-provider.md); its dependencies are not
included in the core or MediaPipe extras.

## Local model assets

Supply a local model path for each enabled provider. The package excludes
model weights and never downloads them at runtime. Follow
[models/README.md](../models/README.md) for asset provenance, explicit download
instructions, and model-specific license notes. Keep downloaded assets outside
the source tree and record the exact revision and checksum in deployment
records.

## Natural-language instruction compilation

Natural-language instruction compilation uses a local llama.cpp-compatible
server and a local GGUF model. This is separate from the perception providers:
installing `.[perception]` does not install or launch the server. See
[the local instruction compiler guide](local-instruction-compiler.md). For
applications that already know their rule, use `uv.create(rule=...)` and skip
the language-model server.

## Verify the install

```powershell
python -c "import universal_vision as uv; print(uv.__version__)"
python -m pip show universal-vision-library
```

The import smoke check should not import optional provider frameworks. To
verify that boundary explicitly:

```powershell
python -c "import sys, universal_vision; print([name for name in ('cv2', 'mediapipe', 'torch', 'torchvision', 'ultralytics') if name in sys.modules])"
```

The result should be an empty list in a core-only environment.
