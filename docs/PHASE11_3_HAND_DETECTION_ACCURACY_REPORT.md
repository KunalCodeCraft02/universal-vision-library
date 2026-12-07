# Phase 11.3 — Ground-Truth Hand Detection Benchmark

**Status: PARTIAL**

**Baseline revision audited:** `4f7a5b029f4d6c9463d737fd58d22ae20eed3649`.

Only human-assigned labels are admissible as ground truth. Ambiguous frames are excluded from binary metrics. Frame-level detection is not gesture-recognition accuracy.

## Dataset and provenance

- Annotation schema: `1.0.0`.
- Landmark coordinate system: `normalized_image_xy_0_to_1`.
- Dataset split method: Keep each complete source video/recording session in one split. The two licensed pilot assets are explicitly assigned to development and validation; no held-out test session is available. Seed 113 is recorded for the future group-level randomized split once enough separately licensed sessions are added.
- Split seed: `113`.
- Annotation license: `not assigned; maintainer review required`.
- Selected split: `test`; videos: 0; annotations: 0; ambiguous: 0.
- Total annotation rows: 0.
- Source videos are referenced in place and are not copied into the dataset.

| Split | Video groups | Labelled frames | Ambiguous frames |
|---|---:|---:|---:|
| development | 1 | 0 | 0 |
| validation | 1 | 0 | 0 |
| test | 0 | 0 | 0 |

| Video ID | Source | License | Attribution requirement | Split | Duration | FPS | Resolution | SHA-256 |
|---|---|---|---|---|---:|---:|---:|---|
| `pixabay_woman_waving` | SYG_Anime, Woman, waving, videoconference, https://pixabay.com/videos/woman-waving-videoconference-130648/ | Pixabay Content License | Attribution is not required according to the asset manifest; source and creator are retained here for provenance. | development | 25.72s | 25.000 | 3840×2160 | `7398ecca51dff5a2f03f469f291d3849055ec13e1b796ca88e55aef5b077ce3c` |
| `wikimedia_handwave_example` | NMu11er, HandWaveExample.webm, Wikimedia Commons, https://commons.wikimedia.org/wiki/File:HandWaveExample.webm | Creative Commons Attribution-ShareAlike 4.0 International | NMu11er, “HandWaveExample.webm”, Wikimedia Commons, https://commons.wikimedia.org/wiki/File:HandWaveExample.webm, licensed CC BY-SA 4.0. No edits to the source video were made. | validation | 5.20s | 30.000 | 1920×1080 | `4be68b156d3281f5c4c2a777c75060479635eb75486b704f183a70c5db08972e` |

Excluded local inventory with unknown provenance/license is recorded below. It is not a distributable dataset and is never used for benchmark inference.

| File | FPS | Duration | Resolution | SHA-256 | Attribution | Decision |
|---|---:|---:|---:|---|---|---|
| `data/videos/hand_fist.mp4` | 25.000 | 18.88s | 4096×2160 | `2e04047d7d309485fd43407c3db7a269b50d013b5f3713b2feba70930152bded` | Unknown | Excluded: provenance and license are undocumented. |
| `data/videos/hand_gestures.mp4` | 25.000 | 10.24s | 2160×3840 | `6ca368718345a4283f265a7bbffa95564887c6e491a81f1753f5ea7e28d59a4e` | Unknown | Excluded: provenance and license are undocumented. |
| `data/videos/hand_index.mp4` | 25.000 | 7.16s | 3840×2160 | `6c386c14eb50a77427dfd8f523a1dc971990d585c5a08aca876024ae036d3667` | Unknown | Excluded: provenance and license are undocumented. |
| `data/videos/hand_open.mp4` | 30.000 | 8.23s | 3840×2160 | `d5484341f1d896d96fd8d5d38c7d205b622d37e9c6a4d04e75d13e233b41f38c` | Unknown | Excluded: provenance and license are undocumented. |
| `data/videos/hand_peace.mp4` | 25.000 | 7.68s | 1920×1080 | `d77e10db76ea04ec230b03812e73a6177fad0cc84d822e27de603d1e68e3f85b` | Unknown | Excluded: provenance and license are undocumented; video2.mp4 is byte-identical and is not counted independently. |
| `data/videos/video2.mp4` | 25.000 | 7.68s | 1920×1080 | `d77e10db76ea04ec230b03812e73a6177fad0cc84d822e27de603d1e68e3f85b` | Unknown | Excluded and not counted independently: SHA-256 exactly matches hand_peace.mp4. |
| `data/videos/hand_three.mp4` | 23.976 | 10.01s | 2160×3840 | `ac74b7128784ba566fd477b3c7b61f72dd8a4882efb54155db38be0288806336` | Unknown | Excluded: provenance and license are undocumented. |
| `video.mp4` | 25.000 | 6.08s | 1920×1080 | `5fdba70f11d64e478cf7c29df9317ca484664e6cf02af021b0f06e0c1b37d94e` | Unknown | Excluded: provenance and license are undocumented. |

Local model inventory (not included in this repository):

| Path | Size (bytes) | SHA-256 |
|---|---:|---|
| `models/hand_landmarker.task` | 7819105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `models/face_landmarker.task` | 3758596 | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `models/pose_landmarker_lite.task` | 5777746 | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` |
| `models/efficientdet_lite0.tflite` | 13836895 | `40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58` |
| `models/SmolLM2-135M-Instruct-Q3_K_M.gguf` | 93511232 | `61c69fc5ce91982e26c625d43be5c3c7f0f774da22f4fa4e45c37a80a22ddad4` |
| `models-local/yolo26n.pt` | 5544453 | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |

Model files were present locally and are ignored by Git. The model README describes upstream asset repositories/licenses, but the origin/revision of each exact local artifact was not independently established during this benchmark phase.

## Annotation protocol and split

Human annotators use the original decoded frame in the annotation tool. The detector is never run by that tool and never supplies labels. Presence labels are `present`, `absent`, or `ambiguous`; ambiguous frames are excluded. Frame identity is `video_id` + zero-based `frame_index`; timestamps are nominal CFR frame timestamps rounded to milliseconds. Landmark coordinates are normalized to image width/height.

No webcam footage has been added; capture it only for this dataset with explicit participant consent and a documented right to retain and share it.

Splits are grouped by complete video/recording session; a session cannot occur in more than one split. The two licensed clips currently occupy development and validation. There is no held-out test recording, so a held-out test score is unavailable and threshold tuning must not use validation/test interchangeably.

## Model and configuration

- Python / UVL / OpenCV / MediaPipe / NumPy / Pydantic: 3.11.9 / 0.1.0 / 5.1.0 / 1.2.3 / 2.4.6 / 2.14.4.
- Model: `models/hand_landmarker.task` (7819105 bytes), SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
- Existing UVL adapter config: `{"adapter": "MediaPipeHandLandmarker", "delegate": "CPU", "max_hands": 4, "min_hand_detection_confidence": 0.5, "min_hand_presence_confidence": 0.5, "min_tracking_confidence": 0.5, "running_mode": "VIDEO"}`.

## Detection metrics

| TP | FP | FN | TN | Ambiguous excluded | Precision | Recall | F1 | Detection rate | FP/frame |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | N/A | N/A | N/A | N/A | N/A |

Frame detection rate is the fraction of labelled, non-ambiguous frames where at least one hand was detected. It is not gesture recognition accuracy.

## Results by condition

### Lighting

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Distance

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Orientation

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Occlusion

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Blur

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Visibility

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Hand Pose

| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Landmark metrics

Reference scale: diagonal of the human-labelled hand landmark bounding box. PCK thresholds are 0.05 and 0.10 times that diagonal. Hand matching minimizes total landmark-centroid distance in normalized image coordinates.

| Point group | Count | Mean normalized error | Median normalized error | PCK@0.05 | PCK@0.10 |
|---|---:|---:|---:|---:|---:|
| visible | 0 | N/A | N/A | N/A | N/A |
| occluded | 0 | N/A | N/A | N/A | N/A |

## Failure examples

No labelled false positives or false negatives are available.

## Limitations and reproduction

No human annotations have been completed. Accuracy metrics are unavailable, no failure examples can be claimed, and UVL hand-detection accuracy has not been established. The two licensed source videos do not cover the planned range of poses, lighting, occlusion, distance, orientation, and blur. No statistical-significance claim is made.

Annotate frames with `python scripts/annotate_hand_dataset.py --video-id <video_id> --every-n-frames 25 --max-frames 20`; the tool resumes from `annotations.local.json` and saves only human-entered labels. Then run `python scripts/benchmark_hand_detection.py --split development --annotations data/hand_detection_benchmark/annotations.local.json` and, after freezing thresholds, run the same command with `--split test`. Model downloads and dependency installation are not performed.

The software remains under AGPL-3.0-only. Source-video licenses remain asset-specific; the annotation dataset license is unassigned pending maintainer review. UVL is not marked Production Ready.
