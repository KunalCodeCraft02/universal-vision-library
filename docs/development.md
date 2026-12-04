# Development and testing

Use Python 3.11 or newer. From the repository root, install the development
extra into a virtual environment:

```powershell
python -m pip install -e ".[dev]"
```

The development extra includes the test and build requirements, including
NumPy. CI runs the core tests and byte-compilation on Python 3.11–3.14 on
Windows and Ubuntu. Optional model/provider integration tests require their
own packages and local assets; CI does not download weights.

## Focused and complete checks

```powershell
python -m pytest tests/test_temporal_hand_motion.py
python -m pytest
python -m compileall universal_vision examples tests
```

Build both source and wheel distributions:

```powershell
python -m build
```

`MANIFEST.in` includes the user/developer documentation, runnable examples,
the core license, and third-party notices in the source distribution. It
excludes tests, local data, downloaded models, environments, and validation
video/log artifacts. Inspect `dist/` before distributing a build.

## Optional integrations

Install only the extra required by the integration under test. The MediaPipe
assets and their licenses are listed in [models/README.md](../models/README.md).
The Ultralytics provider has a separate environment and licensing discussion
in [ultralytics-provider.md](ultralytics-provider.md). Never add local model
weights, videos, datasets, or generated JSONL logs to a release artifact.

The authoritative automated checks are defined in
[.github/workflows/ci.yml](../.github/workflows/ci.yml).
