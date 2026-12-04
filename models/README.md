# MediaPipe model assets

Model weights are intentionally excluded from this repository and Python
source distributions. Download only the task models you plan to enable, keep
them outside the package source tree, and pass each local file path to its
adapter. No adapter downloads weights at runtime.

## Download commands

Install the optional package extra first:

```powershell
python -m pip install -e ".[perception]"
python -m pip install huggingface_hub
```

Download assets into a user-selected directory (replace `models-local` with a
path that is not committed to this repository):

```powershell
hf download litert-community/MediaPipe-HandLandmarker-Full hand_landmarker.task --local-dir models-local/hand
hf download litert-community/MediaPipe-FaceLandmarker face_landmarker.task --local-dir models-local/face
hf download litert-community/MediaPipe-PoseLandmarker-Lite pose_landmarker_lite.task --local-dir models-local/pose
hf download litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0 efficientdet_lite0_int8.tflite --local-dir models-local/object
```

Set integration-test paths when you have the corresponding model files:

```powershell
$env:UVL_HAND_MODEL = "models-local/hand/hand_landmarker.task"
$env:UVL_FACE_MODEL = "models-local/face/face_landmarker.task"
$env:UVL_POSE_MODEL = "models-local/pose/pose_landmarker_lite.task"
$env:UVL_OBJECT_MODEL = "models-local/object/efficientdet_lite0_int8.tflite"
pytest -m integration
```

The GGUF task tests use MediaPipe Tasks VIDEO mode and require increasing frame
timestamps. Current adapters use CPU delegates. They expect RGB input after
`FramePreprocessor`; frame sources emit OpenCV BGR frames, so preprocess them
before inference (the detector adapters also normalize BGR frames themselves).

## Optional Holistic Landmarker

The Phase 6 backend requires a local Holistic model bundle path and never
downloads or extracts one. Configure it explicitly through a closed provider
record, for example `VisionConfig(instruction="Detect visible hands",
provider_backends=({"provider": "mediapipe", "backend": "holistic",
"model_path": "models-local/holistic/holistic_landmarker.task"},))`, or register
`MediaPipeHolisticBackend` directly. To install the optional supported API use
`python -m pip install -e ".[holistic]"`; this extra declares
`mediapipe>=0.10.33`, where the Python Holistic Tasks API is exposed again.
UVL does not upgrade an already installed runtime.

The backend emits separate body, face and explicitly labelled left/right hand
detections from a single subject. Normalized image x/y are retained; normalized
z stays in the upstream reference space (hip midpoint for pose and head center
for face). World landmarks are intentionally omitted because their x/y are in
meters and the current `Landmark` contract accepts normalized image coordinates
only. Face blendshape scores are emitted only when enabled and are not
interpreted as eye state, emotion, or gesture labels. Run the local video
visualizer with `python examples/validate_holistic_video.py video.mp4 --model
models-local/holistic/holistic_landmarker.task`; it prints per-frame counts and
draws body, face, and each hand's landmarks and boxes.

## Model license and provenance

The referenced LiteRT Community model repositories identify these exact
artifacts as Apache License 2.0. Verify the model card and bundled notices for
the revision you download, keep attribution/license notices if redistributing,
and record the resolved revision and SHA-256 in your deployment inventory.
The MediaPipe Python package is separate software with its own Apache-2.0
license and third-party notices. A model repository license does not license
input images, downstream datasets, or derived data.

| Adapter | Artifact | Declared model license | Repository |
|---|---|---|---|
| Hand | `hand_landmarker.task` | Apache-2.0 | [MediaPipe Hand Landmarker Full](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) |
| Face | `face_landmarker.task` | Apache-2.0 | [MediaPipe Face Landmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) |
| Pose | `pose_landmarker_lite.task` | Apache-2.0 | [MediaPipe Pose Landmarker Lite](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite) |
| Object | `efficientdet_lite0_int8.tflite` | Apache-2.0 | [MediaPipe EfficientDet-Lite0 Object Detector](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0) |

Upstream task documentation: [Hand](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python), [Face](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python), [Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python), [Object Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector/python).
