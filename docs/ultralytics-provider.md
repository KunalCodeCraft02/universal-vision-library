# Optional Ultralytics YOLO provider

The optional provider adds object detection and native object tracking through
Ultralytics. It is not enabled by default. The existing MediaPipe ObjectDetector
remains the default provider for `VisionConfig.modules` and existing examples.
Both providers are independent; UVL does not merge their track identities.

## License and distribution

UVL-authored source is AGPL-3.0-only. The Ultralytics community package and
YOLO26n checkpoint are AGPL-3.0 by default. Ultralytics' current guidance says
the applicable entire project must be released under AGPL-3.0 when using its
community AGPL code or models. Proprietary/private production use and
commercial deployment must be reassessed against the current Ultralytics
Enterprise licensing terms. See `TECHNICAL_DECISIONS.md` D-015 and
`THIRD_PARTY_NOTICES.md`. This guide is not legal advice.

## Isolated Python 3.11 environment

Keep the provider out of UVL's primary MediaPipe environment. On Windows,
create a separate environment and install a CPU PyTorch build first:

```powershell
py -3.11 -m venv .venv-yolo
.\.venv-yolo\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[yolo]"
python -c "import torch, ultralytics; print('torch', torch.__version__); print('ultralytics', ultralytics.__version__)"
```

For CUDA 13.2, replace the CPU wheel index above with
`https://download.pytorch.org/whl/cu132`; use the official
[PyTorch selector](https://pytorch.org/get-started/locally/) for other supported
CUDA builds. Then configure `device="cuda:0"`. CPU remains the default
(`device="cpu"`). Check `torch.cuda.is_available()` on the target host.

UVL pins Ultralytics to `8.4.220`, PyTorch to `2.15.0`, and torchvision to
`0.29.2`. Official PyPI metadata provides CPython 3.11 Windows wheels for
PyTorch 2.15.0 and a Windows wheel for torchvision 0.29.2. PyTorch 2.15 supports Python 3.11, and
the PyTorch release notes state the torchvision 0.29 ABI family works with
PyTorch 2.15. These are metadata/documentation compatibility checks. In this
workspace, package resolution could not reach PyPI through the configured
proxy, so the pinned stack was not installed or runtime-tested. See
`THIRD_PARTY_NOTICES.md`; do not treat this as successful native inference.

## Local model and public API

Acquire the official `yolo26n.pt` checkpoint separately and provide its local
path. UVL will not download an alias or checkpoint. Never commit the checkpoint
to the UVL repository. Optionally set `sha256` to an expected 64-character
hex digest; compute the hash of the exact local file, for example:

```powershell
Get-FileHash .\models-local\yolo26n.pt -Algorithm SHA256
```

Explicit provider selection through the public API:

```python
import universal_vision as uv

vision = uv.create(config={
    "rule": {
        "rule_id": "object_present",
        "condition": {
            "kind": "CONDITION",
            "operator": "ENTITY_PRESENT",
            "entity_type": "object",
        },
    },
    "input_kind": "video",
    "input_path": "input.mp4",
    "provider_backends": [{
        "provider": "ultralytics",
        "backend": "objects",
        "model_path": "models-local/yolo26n.pt",
        "device": "cpu",
        "confidence_threshold": 0.25,
        "tracking_enabled": False,
    }],
})
try:
    vision.preview(show_boxes=True, show_labels=True, show_confidence=True)
finally:
    vision.stop()
```

The closed provider config rejects unknown fields and arbitrary import paths.
The adapter validates that the local file exists before importing Ultralytics,
then verifies the loaded checkpoint reports the `detect` task. Detection boxes
use Ultralytics' normalized `boxes.xyxyn`, class IDs come from `boxes.cls`,
scores from `boxes.conf`, and labels from `result.names`. `SceneState` keeps
the frame timestamp; observation attributes retain provider, model identifier,
source checkpoint path, device, class ID, and stream metadata.

## Tracking and stream identity

Tracking defaults off. When enabled, the adapter calls `model.track(...,
persist=True)` with the configured built-in tracker (`botsort.yaml`,
`bytetrack.yaml`, or `ocsort.yaml`). Tracker state is held in an independent
model instance for each stream. Built-in video/camera sources assign a unique
`Frame.stream_id`; callers constructing frames directly should set a stable,
unique stream ID. On stream completion call `vision.reset_stream(stream_id)`;
closing the session closes all stream models. A native `boxes.id` is preserved
and namespaced by provider, stream, and generation. If the result has no native
ID, UVL leaves `Entity.tracking_id` absent; it does not substitute its IoU
associator for this provider's tracking output. With tracking disabled, no
tracking capability or IDs are emitted.

The video example can write object observations as JSON Lines with
`python examples/ultralytics_video.py input.mp4 --model models-local/yolo26n.pt --track --log-tracks`.
The default log path is `input.tracks.jsonl`; pass a path after `--log-tracks`
to choose another. Each record includes the frame number, timestamp, class,
native tracker ID (null when absent), provider, stream ID, and confidence. At
completion the example reports tracked observations, unique native IDs,
observations per ID, and frame numbers where at least one object's tracker ID
was absent. IDs in the log are the raw provider IDs; `Entity.tracking_id` in
UVL's scene is the provider/stream/generation-namespaced identity.

## Limitations

- This backend advertises object entities, classes, confidence, normalized
  bounding boxes, and (only when enabled) tracking. It does not provide hands,
  face, pose, segmentation, or action-recognition capabilities.
- Confidence values are provider/model-specific and are not calibrated against
  MediaPipe scores.
- Model provenance is recorded in `THIRD_PARTY_NOTICES.md`. No official
  checkpoint SHA-256 was listed in the reviewed release metadata; a caller can
  enforce a locally recorded digest with the configuration field.
- CPU/GPU native execution and actual YOLO26n detections remain unverified in
  this workspace. The optional integration test requires
  `UVL_YOLO_MODEL` and the isolated `yolo` environment.
