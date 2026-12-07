# Hand detection benchmark pilot

The versioned [manifest](manifest.json) records asset fingerprints, source
licenses, split groups, and local files excluded for unknown provenance. Source
videos are referenced in their existing locations; this directory does not
contain copies. Do not copy webcam recordings or add private footage without
explicit participant consent and permission to retain and share it.

The [annotation schema](annotations.template.json) is version `1.0.0`.
Coordinates use normalized image space (`x` from left to right and `y` from
top to bottom, both in `[0, 1]`). Frames are identified by video ID and
zero-based decoded frame index; the timestamp is the nominal constant-frame-rate
timestamp rounded to milliseconds. Each annotated hand can contain the fixed
21-point MediaPipe hand topology. Every point explicitly records visibility
and coordinate validity. Invalid/unavailable coordinates must be `null`.

## Human annotation

The tool displays original decoded frames and does not run or display UVL or
MediaPipe predictions. It saves only human-entered labels and supports resume
by skipping already annotated frame references:

```powershell
.\.venv\Scripts\python.exe scripts\annotate_hand_dataset.py --video-id pixabay_woman_waving --every-n-frames 25 --max-frames 20
.\.venv\Scripts\python.exe scripts\annotate_hand_dataset.py --video-id wikimedia_handwave_example --every-n-frames 10 --max-frames 20
```

Default labels in `annotations.local.json` stay untracked. In the frame window,
press `p` for present, `a` for absent, `u` for ambiguous, `s` to skip, or `q`
to save and quit. For present frames the tool asks for hand count, conditions,
and pose labels. Optional landmark entry collects wrist-to-fingertip points in
the canonical 21-point order; click a visible point, press `n` when that point
is not visibly annotatable, `u` to undo, and `q` to cancel the current
landmark sequence. Ambiguous frames are never used as binary negatives.

Review annotations independently of the evaluated model. If a frame cannot be
labelled reliably, use `ambiguous`, not `absent`. Use condition values
`unknown` when the recording does not support a reliable judgment. Ensure the
pilot eventually contains open palms, fists, peace signs, pointing, other
poses, no-hand frames, occlusion, multiple distances, lighting, orientations,
and blur before drawing broad conclusions. The current two licensed videos
primarily show waving and are not sufficient for that composition.

## Split and license

Splits are assigned to complete video/session groups. The current two eligible
licensed source videos are in development and validation; there is no test
recording, so no held-out test score can be computed. The split seed and
methodology are recorded in the manifest. The local `data/videos` clips and
root `video.mp4` lack documented provenance/license and are excluded; their
SHA-256-identical `video2.mp4` / `hand_peace.mp4` pair is counted once in the
inventory and neither is included in the benchmark.

The software remains AGPL-3.0-only. Source-video license terms are
asset-specific and recorded in the manifest. The annotation dataset license
has not been assigned; obtain maintainer review before redistributing
annotations. The source videos and all model files remain outside this
directory and must not be added to a commit.

## Benchmark

After annotating, run the development split first. Do not use the test split
for threshold tuning:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_hand_detection.py --split development --annotations data\hand_detection_benchmark\annotations.local.json
.\.venv\Scripts\python.exe scripts\benchmark_hand_detection.py --split validation --annotations data\hand_detection_benchmark\annotations.local.json
.\.venv\Scripts\python.exe scripts\benchmark_hand_detection.py --split test --annotations data\hand_detection_benchmark\annotations.local.json
```

The benchmark uses the existing local `models/hand_landmarker.task` and
`MediaPipeHandLandmarker` settings unchanged. It writes deterministic JSON
metrics to the ignored `results.json` and updates the Phase 11.3 Markdown
report. It does not install dependencies, download models, alter annotations,
or modify model weights.
