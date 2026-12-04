# Deterministic individual finger states

`HandFeatureRecognizer` consumes a UVL `Entity` and `Observation`; it has no
MediaPipe or model-runtime dependency. Activation is opt-in with
`VisionConfig.hand_feature_recognition=True` (or
`PerceptionManager.enable_hand_feature_recognition()` for a custom manager).
The `hands.finger_states` capability is exposed only when recognition is
active and a registered backend declares `hands.landmarks`.

## Supported topology and coordinates

Only topology ID `hand_21` is recognized. UVL's inspected MediaPipe hand and
Holistic adapters emit these names and order:

| Indices | Names |
|---|---|
| 0 | wrist |
| 1â€“4 | thumb_cmc, thumb_mcp, thumb_ip, thumb_tip |
| 5â€“8 | index_mcp, index_pip, index_dip, index_tip |
| 9â€“12 | middle_mcp, middle_pip, middle_dip, middle_tip |
| 13â€“16 | ring_mcp, ring_pip, ring_dip, ring_tip |
| 17â€“20 | pinky_mcp, pinky_pip, pinky_dip, pinky_tip |

An ordered, named subset can be evaluated so missing points produce explicit
unknown states and diagnostics. Reordered points, unrecognized names, or other
topology identifiers are unsupported and never remapped. Coordinates must be
tagged `coordinate_space="normalized_image"`; the recognizer requires the
source image dimensions and internally uses aspect-corrected pixel x/y for 2D
geometry. It does not use metric 3D distances. UVL's MediaPipe frame
preprocessor changes color order only and does not mirror frames.

MediaPipe handedness is passed through from the provider's explicit category.
UVL does not infer it from screen position. MediaPipe handedness conventions
can depend on whether the input itself is mirrored (selfie-style); UVL does not
automatically mirror input, so callers should interpret labels according to
their camera/video preprocessing. Missing or non-left/right labels are unknown.

## Geometry and uncertainty

Four non-thumb fingers use internal 2D PIP and DIP angles, plus fingertip
chord-to-joint-chain length ratio. Thumb classification uses CMC-to-tip
palm-relative distance and MCP/IP internal angles. Palm scale is wrist to
middle MCP. Angles and ratios are invariant to in-plane rotation and uniform
scale; foreshortening, out-of-plane orientation, occlusion, and perspective can
still make geometry ambiguous.

Defaults are explicit and closed-configurable through
`HandFeatureRecognizerConfig`:

| Threshold | Default |
|---|---:|
| Minimum per-landmark confidence | 0.25 |
| Extended PIP/DIP angle | at least 155Â° |
| Folded PIP/DIP angle | at most 125Â° |
| Extended chord/chain ratio | at least 0.88 |
| Folded chord/chain ratio | at most 0.76 |
| Minimum normalized palm scale | 0.015 |
| Thumb extended CMC-tip/palm ratio | at least 0.62 |
| Thumb folded CMC-tip/palm ratio | at most 0.48 |

Thresholds must leave an ambiguity interval; invalid overlapping threshold
configurations are rejected. Missing, low-confidence, degenerate, or ambiguous
geometry yields `UNKNOWN`; no landmark or confidence is fabricated. The result
reports measured internal angles, geometry status, absent/invalid landmark
names, whether per-landmark confidence was supplied, handedness, source,
topology, and the input tracking ID. Recognition is stateless; multiple hands
are recognized independently, and any ID used downstream is supplied by the
existing UVL scene identity mechanism.

## Rules and preview

When active, the manager adds the five state strings to each compatible hand
observation under `finger_states`. `FINGER_STATE_IS` conditions name one of
`thumb`, `index`, `middle`, `ring`, or `pinky` and request `EXTENDED` or
`FOLDED`. Unknown or missing states never match. Example rule:

```json
{"kind":"CONDITION","operator":"FINGER_STATE_IS","entity_type":"hand",
 "attribute":"index","value":"EXTENDED"}
```

Run `python examples/hand_finger_states.py VIDEO --model LOCAL_HAND_MODEL.task`
to view real MediaPipe landmarks beside a separate hand-state panel; the video
is letterboxed without stretching and the panel does not cover the image. The
example writes `VIDEO.hand-finger-states.jsonl` by default; use `--log-jsonl`
to choose another destination. It prints per-finger counts for all three
states at end of video. Press `q` to quit. No
gesture combination (open palm, fist, pinch, pointing, or action) is inferred.
No labelled-video accuracy evaluation has been performed; behavior in
real-world conditions is unverified.


## Phase 10.1.2 real-video diagnosis (2026-12-04)

The three checked-in JSONL files were counted frame by frame. Their record
format contains frame number, timestamp, hand/entity/tracking IDs, handedness,
and the five state strings. It does **not** contain source landmarks, the
recognizer's joint angles, geometry-quality/reason fields, per-landmark
confidence, or image orientation. Consequently, these logs cannot establish
whether an UNKNOWN came from low visibility, a degenerate joint, or ambiguous
2D geometry, nor correlate changes with measured hand orientation. MediaPipe
hand landmarks from the Tasks adapter have `confidence=None`; no per-landmark
visibility is exposed there. State UNKNOWN is not evidence of low visibility.

The video images and state-vector runs establish that these files are not
uniform single-pose validation sequences:

| Clip | Hand observations / frames | State-vector intervals (thumb/index/middle/ring/pinky) | Finding |
|---|---:|---|---|
| `hand_open` | 247 / 247 | Frames 1?247 consist of 68 runs. Thumb is EXTENDED in all frames; middle and ring are UNKNOWN in all frames; index is EXTENDED only at 35 isolated frames; pinky is EXTENDED in 136 frames. | The inspected beginning, middle, and end frames show a strongly oblique, partly occluded hand. Longest stable state vector is frames 20?100 (`E/U/U/U/E`). No measured landmark data is available to attribute UNKNOWNs more specifically. |
| `hand_fist` | 402 observations in frames 25?426 of a 472-frame video | 25 (`E/U/U/U/E`); 26?119 (`E/F/F/F/F`); 122?130 mostly extended; frames 133?180 mixed/unstable; 181?353 all EXTENDED; 357?359 mostly folded; 360?422 (`E/F/F/F/F`); 424?426 mixed/partial. | Video samples and state runs show a fist ? open hand ? fist sequence. Frames 181?353 are a different sustained pose than the clip name implies. Most problematic transitions/uncertain intervals are 120?180 and 354?359; the terminal 424?426 records are also partial/unknown. |
| `hand_peace` | 192 / 192 | 1?10 (`U/F/F/F/F`); 11?21 (`E/F/F/F/F`); 22?27 (`E/E/E/F/F`); 28?192 (`U/E/E/F/F`). | It transitions from a closed pose into a sustained peace sign at frame 22. The thumb becomes UNKNOWN from frame 28 through the end. This is a stable pose-specific ambiguity, but no landmarks were logged to determine its geometric cause. |

All three files report one `track-00000001` throughout, with no missing frame
numbers among logged observations. This confirms continuity of the logged UVL
track ID only; it does not prove that MediaPipe maintained the same internal
track identity. `hand_open` handedness is always Right, `hand_fist` always Left,
and `hand_peace` always Right. These labels do not encode orientation; they
must not be read as camera-side evidence. The fist video has 472 frames but
only 402 hand observations (the first logged frame is 25), so 70 frames have no
hand-state record. JSONL frame numbers are one-based callback counts while
entity IDs contain a zero-based source frame index; these are consistent with
the logger's frame numbering and per-frame entity creation.

### Geometry and adapter audit

The documented `hand_21` order matches MediaPipe Hands indices 0?20: wrist;
thumb CMC/MCP/IP/tip; then index, middle, ring, and pinky MCP/PIP/DIP/tip.
Both UVL Tasks and Holistic converters map those indices in that order. They
copy MediaPipe normalized x/y into normalized-image landmarks, preserve z as a
separate field, and label the coordinate space. The recognizer uses only x/y;
it does not mix normalized image coordinates with z or world-meter landmarks.
`Landmark` enforces finite [0,1] image coordinates. The recognizer also checks
finite points and explicit confidence values, ordered unique supported names,
and a non-degenerate wrist-to-middle-MCP scale. Scale and in-plane rotation
are covered by synthetic tests. Out-of-plane rotation, foreshortening,
perspective, partial occlusion, and fingers aligned toward the camera remain
limitations of this 2D method.

Non-thumb measurements use MCP/PIP/DIP/tip internal angles and tip chord over
three-segment chain length; thumb has separate CMC-to-tip/palm ratio and
MCP/IP angles. Degenerate vectors and threshold-intermediate geometries return
UNKNOWN. MediaPipe Tasks hand landmarks do not populate per-point confidence;
the handedness category score is a hand-side score and is not used as landmark
confidence. Thus the 0.25 per-landmark cutoff only applies to providers that
actually supply point confidence. No coordinate/topology defect was found in
the inspected adapters, and no threshold or classifier change is justified by
the available evidence.

Phase 10.1.2 established that the earlier validation JSONL was insufficient for geometric root-cause analysis. Phase 10.1.3 adds optional detailed diagnostics, documented below.


## Phase 10.1.3 optional geometry diagnostics

Diagnostics are disabled by default. `HandFeatureRecognizer.recognize` accepts
`include_diagnostics=True`; the perception manager enables this only through
the explicit `hand_feature_diagnostics` setting. The normal state JSONL remains
unchanged. When requested, the example writes one detailed record per detected
hand/frame:

```powershell
python examples/hand_finger_states.py data/videos/hand_open.mp4 `
  --model models/hand_landmarker.task `
  --diagnostics-jsonl data/videos/hand_open.geometry-diagnostics.jsonl
```

Each diagnostic record includes frame/time, entity and tracking IDs, handedness,
topology and coordinate-space labels, overall missing/invalid landmark lists,
per-finger state and geometry quality, relevant landmark indices and available
x/y/z/confidence/visibility/presence values, computed joint angles, segment
lengths and palm-relative ratios, and active recognizer thresholds. Null values
remain null. The MediaPipe hand adapter does not provide per-landmark
confidence, visibility, or presence. `LOW_VISIBILITY` is therefore not emitted
for these observations. Visibility/presence are retained when supplied by a
provider, but do not affect the unchanged classifier.

UNKNOWN reasons use typed codes `MISSING_LANDMARK`, `INVALID_COORDINATE`,
`LOW_CONFIDENCE`, `DEGENERATE_VECTOR`, `AMBIGUOUS_GEOMETRY`,
`UNSUPPORTED_TOPOLOGY`, and `UNSUPPORTED_COORDINATE_SPACE` when established by
the current geometry path. Reasons are not guessed from visual occlusion.
`geometry_valid` indicates that the needed points and geometry are measurable;
it can be true when classification remains UNKNOWN because measurements fall
inside an ambiguity interval.

### Measured local-video reports

On 2026-12-04, the existing `models/hand_landmarker.task` (7,819,105 bytes)
was used with MediaPipe 1.2.3 and OpenCV 5.1.0 in VIDEO mode. Reports were
written to `data/videos/hand_open.geometry-diagnostics.jsonl`,
`data/videos/hand_fist.geometry-diagnostics.jsonl`, and
`data/videos/hand_peace.geometry-diagnostics.jsonl`. The source dimensions were 3840?2160 (`hand_open`), 4096?2160 (`hand_fist`),
and 1920?1080 (`hand_peace`). Frames without a hand detection produce no
per-hand record.

| Clip | Frames / hand records | UNKNOWN details |
|---|---:|---|
| `hand_open` | 247 / 247 | Index 212, middle 247, ring 247, pinky 111 UNKNOWN. Every relevant landmark passed coordinate/confidence validity checks; both joint angles were calculated for every UNKNOWN. Point confidence, visibility, and presence were absent. The side-on view persists across the clip. |
| `hand_fist` | 472 / 402 | Thumb 3, index 23, middle 11, ring 27, pinky 2 UNKNOWN. All UNKNOWN observations had valid relevant landmarks and calculable angles. Unknowns cluster around pose changes (index 120?180 and 357?359, ring 133?150 and 166?171); the center segment 181?353 classifies all fingers EXTENDED. |
| `hand_peace` | 192 / 192 | Thumb 175 UNKNOWN, while index/middle are EXTENDED in frames 22?192 and ring/pinky are FOLDED in all 192 records. Thumb landmarks and both angles are valid/calculable for every UNKNOWN. |

Every captured UNKNOWN is `AMBIGUOUS_GEOMETRY`; none was attributed to a
missing/invalid relevant point, low confidence, or degenerate joint vector.
MediaPipe supplies no per-point confidence/visibility/presence for these
records. This does not establish that the fingers were visually unoccluded;
the adapter does not emit those per-point assessments.

The thumb has a distinct pattern: UNKNOWN in 3/402 fist, 0/247 open, and
175/192 peace-sign observations. Thumb measurements remain valid/calculable in
the peace UNKNOWN records, indicating ambiguity in the thumb-specific geometry
decision rather than missing thumb points. In the open-hand clip, non-thumb
UNKNOWN values persist with an oblique view. This is consistent with
view-dependent 2D geometry, but is not a quantitative orientation correlation;
the reports do not contain a camera-independent hand orientation estimate.

MediaPipe emitted this warning during real inference:

```text
Using NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI. Provide IMAGE_DIMENSIONS or use PROJECTION_MATRIX.
```

The warning was reproduced. It comes from the MediaPipe graph and is separate
from UVL coordinate-space tagging and validation. No experiment established
that it caused the ambiguous classifications. Source videos are 16:9; current
recognition computes angles and lengths directly from normalized x/y without
pixel-aspect correction. Reported geometry describes that calculation and is
not pixel-isotropic geometry. Recognition decisions were intentionally left
unchanged in this diagnostics phase.

## Phase 10.1.4 aspect-ratio-corrected geometry (2026-12-04)

The confirmed issue was anisotropic use of normalized image coordinates:
normalized x is scaled by image width and normalized y by image height, so
direct Euclidean 2D angles and ratios can vary with frame aspect ratio. The
recognizer now requires validated `(width, height)` from the original `Frame`
and internally converts each source point once to `(x * width, y * height)`.
It translates these points by the wrist, computes 2D angles/lengths in this
source-pixel plane, and normalizes palm-relative measurements by wrist-to-
middle-MCP scale. The existing `minimum_palm_scale=0.015` is interpreted as
the prior normalized threshold times `sqrt(width * height)`, preserving its
meaning for square inputs. Public Detection/Observation landmarks and preview
coordinates remain normalized and unchanged. MediaPipe z remains untouched
and is excluded from all 2D geometry. Missing, malformed, or unsupported
dimensions produce UNKNOWN with `UNSUPPORTED_IMAGE_DIMENSIONS`; no fallback
uses anisotropic normalized values.

The thresholds and decision boundaries were not changed:

| Setting | Value |
|---|---:|
| Minimum supplied landmark confidence | 0.25 |
| Extended joint angle | >=155 degrees |
| Folded joint angle | <=125 degrees |
| Extended non-thumb chord/chain | >=0.88 |
| Folded non-thumb chord/chain | <=0.76 |
| Minimum normalized palm scale | 0.015 |
| Extended thumb CMC-to-tip / palm | >=0.62, with both thumb angles >=155 degrees |
| Folded thumb | either thumb angle <=125 degrees or palm ratio <=0.48 |

Independent synthetic poses verify equivalent states, angles, and palm-relative
ratios when encoded in square, 16:9, 9:16, and 4:3 frames, with rotations and
scale changes. Missing/invalid dimensions cannot produce a classified state.
The dedicated thumb tests cover extension, folding, missing tip, in-plane
rotation, handedness values, and aspect ratios. The thumb classifier remains
separate and intentionally leaves intermediate/side-oriented configurations
UNKNOWN. The open and peace real-video thumb UNKNOWN rates did not improve;
there is not evidence here for changing thumb thresholds or adding a direction
heuristic.

### Measured real-video before/after

The same three videos and existing local model were run again. Original reports
remain at `data/videos/*geometry-diagnostics.jsonl`; Phase 10.1.4 records are
`data/videos/hand_open.geometry-diagnostics-phase10_1_4.jsonl`,
`hand_fist.geometry-diagnostics-phase10_1_4.jsonl`, and
`hand_peace.geometry-diagnostics-phase10_1_4.jsonl`. State JSONL is retained
beside each report as `*.finger-states-phase10_1_4.jsonl`. The machine-readable
comparison is `data/videos/hand-geometry-before-after-phase10_1_4.json`.
All clips retain one UVL tracking ID (`track-00000001`), and hand-observation
counts match the previous run. Every finger has 100% valid geometry in the new
reports; every remaining UNKNOWN has calculable joint angles. This confirms
that those UNKNOWNs remain decision-boundary ambiguity, not missing input.

| Clip / finger | UNKNOWN before | UNKNOWN after | State transitions before -> after |
|---|---:|---:|---:|
| open / thumb | 0/247 (0%) | 0/247 (0%) | 0 -> 0 |
| open / index | 212/247 (85.83%) | 5/247 (2.02%) | 44 -> 10 |
| open / middle | 247/247 (100%) | 154/247 (62.35%) | 0 -> 68 |
| open / ring | 247/247 (100%) | 140/247 (56.68%) | 0 -> 96 |
| open / pinky | 111/247 (44.94%) | 1/247 (0.40%) | 26 -> 2 |
| fist / thumb | 3/402 (0.75%) | 97/402 (24.13%) | 1 -> 3 |
| fist / index | 23/402 (5.72%) | 32/402 (7.96%) | 20 -> 16 |
| fist / middle | 11/402 (2.74%) | 15/402 (3.73%) | 12 -> 10 |
| fist / ring | 27/402 (6.72%) | 30/402 (7.46%) | 12 -> 11 |
| fist / pinky | 2/402 (0.50%) | 3/402 (0.75%) | 5 -> 5 |
| peace / thumb | 175/192 (91.15%) | 182/192 (94.79%) | 2 -> 9 |
| peace / index | 0/192 (0%) | 1/192 (0.52%) | 1 -> 2 |
| peace / middle | 0/192 (0%) | 1/192 (0.52%) | 1 -> 2 |
| peace / ring | 0/192 (0%) | 0/192 (0%) | 0 -> 0 |
| peace / pinky | 0/192 (0%) | 0/192 (0%) | 0 -> 0 |

Transition counts compare successive logged hand observations; they do not count
unobserved video frames as implicit transitions.
Counts are observations, not ground-truth accuracy. The open clip's index and
pinky uncertainty dropped substantially after aspect correction, while middle
and ring remain UNKNOWN for more than half of observations in the oblique,
partly occluded view. Fist transitions still include the existing open-palm
segment and per-frame geometry ambiguity. Peace-sign thumb ambiguity persists
and slightly increases; this phase did not attempt to force a thumb label.
These outcomes support aspect correction for non-thumb geometry but do not
establish overall real-world accuracy. No temporal smoothing was introduced.

Recognizer-only replay of the same 841 recorded observations took 0.0465 s
before the change (0.0553 ms/observation) and a median 0.0454 s across five
post-change runs (0.0540 ms/observation). This is a small replay timing
difference and not a stable performance claim. Measured end-to-end inference plus scene/logging on this CPU run was 17.289 s
(247 frames, 14.29 fps) for open, 29.489 s (472 frames, 16.01 fps) for fist,
and 5.549 s (192 frames, 34.60 fps) for peace. The per-clip variation reflects
runtime/model execution variation; no same-machine pre-change end-to-end timing
was retained, so these values are not an end-to-end before/after comparison.

The NORM_RECT warning reproduced again during inference. Source `Frame.width`
and `.height` are valid, and the Tasks adapter passes an RGB image at that same
resolution to `mp.Image`; preprocessing resizes only when an explicit target
size is configured (none is configured for these runs). The warning originates
from MediaPipe's internal `landmark_projection_calculator`, whose graph emits
the warning about a normalized rect lacking image-dimension metadata. UVL's
geometry now uses actual source dimensions after landmark conversion. No
reproducible evidence shows that the internal projection warning caused the
earlier UNKNOWN states or changed the corrected results; it remains a separate
upstream graph diagnostic and is not suppressed.

Phase 10.1.4 verification on this workspace: focused hand-feature,
hand-validation, perception, scene-contract, and rule suites passed **98 tests**
with **4 skipped**; the complete pytest suite passed **222 tests** with **6
skipped**. All six full-suite skips are optional integrations.

Phase 10.2 adds optional static pattern matching over these existing finger
states. The three supported patterns and strict UNKNOWN behavior are documented
in [static hand gestures](static-hand-gestures.md); it does not change the
finger-state geometry or thresholds above.
