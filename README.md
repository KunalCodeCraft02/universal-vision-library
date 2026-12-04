# Universal Vision Library (UVL)

**Status: Developer Preview.** UVL is a modular Python computer-vision
orchestration library. It connects perception providers to standardized scene
observations, deterministic recognition, temporal analysis, rules, and
structured developer events.

UVL is an orchestration and recognition layer, not a replacement for every
object detector, landmark model, or other perception system. Providers perform
the underlying inference; UVL normalizes their results and evaluates supported
capabilities. Model weights are not bundled or downloaded automatically.

## Architecture

```text
Perception Provider → Standardized SceneState → Recognition Engine
                   → Rule Engine → Events and Developer Callbacks
```

Rules consume UVL scene contracts rather than provider-specific runtime
objects. Capability validation rejects unsupported requests instead of
approximating them.

## Capabilities and validation status

| Capability | Implementation and evidence |
|---|---|
| Standardized scenes and providers | Capability-based provider orchestration and immutable `SceneState` contracts are implemented. MediaPipe Tasks covers hands, face, pose, and objects; MediaPipe Holistic and Ultralytics YOLO are optional providers. Each needs its own dependencies and local assets. |
| Rules and events | Deterministic declarative rules, capability checks, temporal operators, and developer event callbacks are implemented. |
| Diagnostics | Supported validation and example workflows can emit structured JSONL observations/events; generated run logs are local artifacts, not source fixtures. |
| Hand features and gestures | Opt-in finger-state and static recognition supports `PEACE_SIGN`, `POINTING`, and `OPEN_PALM`; temporal hand gestures debounce those existing labels. Closed fist and pinch are not supported. |
| Raised-hand and temporal pose actions | Opt-in deterministic geometry and temporal transitions are implemented. Real-world accuracy has not been evaluated. |
| Temporal hand motion | The opt-in lateral `WAVING` recognizer has limited positive evidence from two licensed clips. No real-video `WAVING_ENDED` from reliable inactivity has been observed, and this is not a broad accuracy evaluation. |
| Natural-language instructions | A local instruction compiler is implemented. It requires a local llama.cpp-compatible server and GGUF model; explicit rules can be used without either. |
| Optional native providers | The Ultralytics adapter is implemented, but native checkpoint inference and compatibility across target environments remain unverified. Provider/model combinations should be validated locally. |

These are developer-preview capabilities, not a production-readiness or
general computer-vision accuracy claim. Hosted CI passed on 2026-12-04 for
commit `854779f`: all eight Windows/Linux Python matrix jobs and the source
and wheel distribution build succeeded ([run](https://github.com/KunalCodeCraft02/universal-vision-library/actions/runs/47375690988)).
This does not validate optional native model/provider integrations. Broad
real-world accuracy evaluation, GUI/webcam quick-start validation, end-to-end
performance benchmarking, and formal release approval remain outstanding.
See [project status](PROJECT_STATUS.md) and the
[V1 readiness report](docs/V1_RELEASE_READINESS_REPORT.md) for the evidence
and remaining gates.

## Installation

UVL requires Python 3.11 or newer. The core install contains Pydantic and does
not install OpenCV, MediaPipe, PyTorch, or Ultralytics:

```powershell
python -m pip install .
```

For development and tests:

```powershell
python -m pip install -e ".[dev]"
```

For MediaPipe Tasks and OpenCV-backed camera, image, and video sources:

```powershell
python -m pip install -e ".[perception]"
```

Holistic support uses the separate `holistic` extra. Ultralytics uses a
separate `yolo` extra and licensing/runtime guidance; see the
[Ultralytics provider guide](docs/ultralytics-provider.md). See the
[installation guide](docs/installation.md) for the complete setup and optional
dependency boundaries.

## Quick start

The [quick-start guide](docs/quick-start.md) and
[runnable example](examples/quick_start.py) process a local video with an
explicit hand rule, scene callback, and opt-in static/temporal hand-gesture
recognition:

```powershell
python -m pip install -e ".[perception]"
python examples/quick_start.py path\to\video.mp4 --model models-local\hand\hand_landmarker.task
```

Supply a video and a compatible local model path. Preview requires OpenCV with
GUI support. UVL does not download models.

## Documentation

- **API and rules:** [Public API](docs/public-api.md) ·
  [Rule language](docs/rule-language.md) ·
  [Scene contract](docs/scene-contract.md)
- **Providers and setup:** [Installation](docs/installation.md) ·
  [Model setup and provenance](models/README.md) ·
  [Ultralytics provider](docs/ultralytics-provider.md) ·
  [Local instruction compiler](docs/local-instruction-compiler.md)
- **Recognition:** [Finger states](docs/hand-finger-recognition.md) ·
  [Static hand gestures](docs/static-hand-gestures.md) ·
  [Raised hands](docs/raised-hand-recognition.md)
- **Temporal behavior:** [Hand gestures](docs/temporal-hand-gestures.md) ·
  [Pose actions](docs/temporal-pose-actions.md) ·
  [Hand motion and validation limits](docs/temporal-hand-motion.md)
- **Developer help:** [Troubleshooting](docs/troubleshooting.md) ·
  [Development and testing](docs/development.md) ·
  [Runnable examples](examples/README.md)

## Models and local data

Obtain only the model assets required by the selected provider, keep them
outside the source repository, and configure explicit local paths. See
[models/README.md](models/README.md) for supported assets, provenance, and
license notes. A model/framework license does not replace or extend another
component's license.

The local instruction compiler also needs a separately obtained GGUF file and
a running local llama.cpp-compatible server. Neither is included in the core
install. Use an explicit declarative rule to avoid language-model compilation
when it is not needed.

## Testing

Install the `dev` extra, then run:

```powershell
python -m pytest
python -m compileall universal_vision examples tests
```

Optional model integration tests require explicitly supplied local assets;
CI does not download model weights. See [development and testing](docs/development.md)
for package-build and workflow details.

## License

UVL-authored code is licensed under **GNU AGPL-3.0-only**; see [LICENSE](LICENSE).
Third-party code, model provenance, dependency notes, and applicable notices
are recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Optional
providers and model checkpoints can have separate terms; review their
individual notices before use or redistribution.
