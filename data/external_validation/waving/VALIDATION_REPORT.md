# Phase 10.6.2 — Real-video waving validation

**Run date:** 2026-12-04

**Project:** `UVL-Phase4.1-implemented`

**Result:** **Partial positive validation**

The existing recognizer produced `WAVING_STARTED` after the configured
three-reversal criterion on visually inspected waving footage from both
sources. It did not emit `WAVING_ENDED` on either clip: the Commons wave
continues through end-of-file, while the Pixabay track identities disappear
before a reliable inactivity interval. These two clips establish positive
examples, not general real-world accuracy.

## Assets and provenance

See [ASSET_MANIFEST.md](./ASSET_MANIFEST.md) for source URLs, licenses, and
attribution. The Pixabay file was already in the workspace; Wikimedia Commons
was downloaded from its original-file URL. Both remain local validation assets
and must not be committed or redistributed. They do not change UVL's
AGPL-3.0 software license.

| Asset | Bytes | SHA-256 | Dimensions | FPS | Frames | Duration |
|---|---:|---|---:|---:|---:|---:|
| `pixabay_woman_waving.mp4` | 32,911,398 | `7398ecca51dff5a2f03f469f291d3849055ec13e1b796ca88e55aef5b077ce3c` | 3840×2160 | 25 | 643 | 25.72 s |
| `wikimedia_handwave_example.webm` | 638,674 | `4be68b156d3281f5c4c2a777c75060479635eb75486b704f183a70c5db08972e` | 1920×1080 | 30 | 156 | 5.20 s |

Both videos decoded locally. Representative frames throughout each clip were
assembled into contact sheets and visually inspected. Pixabay's waving hand
and palm are visible, though motion blur and detector gaps are frequent. The
Commons clip shows three people with visible, relatively small hands.

## Implementation and configuration

Verified defaults in `TemporalHandMotionConfig`:

- 3 minimum direction reversals
- 0.5 minimum normalized lateral amplitude (palm widths)
- 1.5-second observation window
- 0.5-second maximum observation gap
- 0.75-second inactivity timeout

The recognizer uses image-plane hand-anchor x displacement normalized by the
index-to-pinky MCP span. It does not compensate for camera movement or infer
3D motion. No thresholds, detector, tracker, or recognition architecture were
changed.

## Visual intervals

| Clip | Approximate visual interval | Classification and context |
|---|---|---|
| Pixabay | 0.0–1.2 s | Preparation; hands mostly below/near the table, no positive interval. |
| Pixabay | 1.2–3.6 s | Repeated greeting wave, visually verified. |
| Pixabay | 3.6–9.3 s | Wave ends; hand/face gesture and mostly held poses, not repeated lateral waving. |
| Pixabay | 9.7–12.4 s | Short hand/arm gesture near the table; ordinary/uncertain movement, not labeled positive. |
| Pixabay | 15.1–17.4 s; 23.7–25.4 s | Hair/face adjustments and other ordinary gestures, not waving positives. |
| Commons | 0.1–5.2 s | Multiple people visibly wave repeatedly throughout the clip. No reliable initial or final stationary interval. |

Pixabay hand observations were absent for 269 of 643 source frames. The first
tracked hand observation was at 1.16 s. Notable no-hand runs include
12.44–15.12 s, 18.48–20.08 s, and 21.24–23.44 s. Commons had observations in
all 156 frames.

## Inference commands and outputs

CLI help was verified with:

```powershell
.\.venv\Scripts\python.exe examples\temporal_hand_motion.py --help
```

Default inference used the local model `models/hand_landmarker.task`:

```powershell
.\.venv\Scripts\python.exe examples\temporal_hand_motion.py data\external_validation\waving\pixabay_woman_waving.mp4 --model models\hand_landmarker.task --jsonl data\external_validation\waving\pixabay_woman_waving.temporal-motion-phase10_6_2.jsonl
.\.venv\Scripts\python.exe examples\temporal_hand_motion.py data\external_validation\waving\wikimedia_handwave_example.webm --model models\hand_landmarker.task --jsonl data\external_validation\waving\wikimedia_handwave_example.temporal-motion-phase10_6_2.jsonl
```

The first outputs preserve the initial run. After correcting idle-only
interruption noise, both clips were rerun without overwriting those logs:

- [Pixabay corrected JSONL](./pixabay_woman_waving.temporal-motion-phase10_6_2-post-fix.jsonl)
- [Wikimedia corrected JSONL](./wikimedia_handwave_example.temporal-motion-phase10_6_2-post-fix.jsonl)

The initial and corrected runs agree on observation/state counts and the
reported wave-start timestamps. Their generated stream/entity IDs and some
landmark snapshots are not byte-identical across independent model runs.

## Positive detections

### Pixabay

The 429 valid hand observations occurred on 374 source frames; 51 frames had
multiple hand observations. There were 46 track IDs, LEFT/RIGHT handedness
labels, and no `UNKNOWN` observations. The detector/association fragmented
throughout the clip.

| Start event | Track / handedness | Candidate → confirmation | First three reversal timestamps | Anchor at confirmation | Amplitude | Window |
|---|---|---|---|---:|---:|---:|
| `WAVING_STARTED` | `track-00000012` / RIGHT | 1.840 → 2.200 s | 2.000, 2.080, 2.200 s | 1709.1 px | 1.128 palm widths | 0.48 s |
| `WAVING_STARTED` | `track-00000014` / RIGHT | 2.920 → 3.320 s | 3.080, 3.200, 3.320 s | 1775.5 px | 1.246 palm widths | 0.48 s |

At those confirmations, the logged rolling x spans imply palm scales of about
211.5 px and 179.9 px, respectively; the raw scale is not serialized. Both
starts fall within the visually verified 1.2–3.6 s wave. These are separate
tracking IDs in the same visual sequence, not evidence of two distinct people
or waves. Each active track was interrupted by `HAND_DISAPPEARED` (2.720 s and
3.560 s), so neither produced an end event.

### Wikimedia Commons

The 613 valid hand observations covered all 156 frames, with four persistent
tracking IDs and LEFT/RIGHT handedness. Two RIGHT-handed tracks remained IDLE
throughout, with peak amplitudes 0.478 and 0.127 palm widths and zero
reversals. Two RIGHT-handed tracks confirmed waving:

| Start event | Track | Candidate → confirmation | First three reversal timestamps | Anchor at confirmation | Amplitude | Window |
|---|---|---|---|---:|---:|---:|
| `WAVING_STARTED` | `track-00000002` | 0.133 → 1.400 s | 0.333, 0.833, 1.400 s | 904.3 px | 4.695 palm widths | 1.367 s |
| `WAVING_STARTED` | `track-00000004` | 0.333 → 1.900 s | 0.900, 1.400, 1.900 s | 737.4 px | 5.657 palm widths | 1.500 s |

The implied palm scales at confirmation are about 29.2 px and 31.4 px. Both
tracks continued alternating direction while `WAVE_CONFIRMED`; later reversals
occurred through approximately 4.77 s. The stream ended at 5.167 s while both
tracks remained active, so each emitted `WAVING_INTERRUPTED` with
`STREAM_TERMINATED`, not `WAVING_ENDED`. The observed reversal counts at
termination were 2 because the sliding window had expired older reversals.

## Negative controls and false-positive analysis

- The Commons stationary/low-motion tracks did not start waving.
- In the Pixabay ordinary-gesture intervals, no track met the three-reversal
  criterion. For example, `track-00000015` (3.56–7.04 s, 88 observations)
  reached one reversal but did not start; its peak amplitude was 17.555 palm
  widths. `track-00000024` (9.72–11.56 s, 47 observations) reached 3.727
  widths but had no reversal. These large excursions show amplitude alone is
  not a wave and expose sensitivity to landmark/scale variation.
- Other short hair/face movements reached at most one reversal and did not
  start.
- Historical Phase 10.6.1 controls also had no starts: `hand_open` peaked at
  0.357, `hand_peace` at 0.399, and `hand_three` at 0.199 palm widths. Gesture
  transitions in `hand_index` (0.945) and `hand_gestures` (0.754) exceeded
  amplitude but had zero reversals.
- Synthetic tests cover stationary hands, landmark jitter, single excursions,
  UNKNOWN observations, identity changes, and start/end lifecycle.

Candidate interruptions can still occur for a single large movement that has
not become a confirmed wave. The corrected payload includes
`candidate_start_timestamp`; it does not report a `WAVING_STARTED` event.

## Interruption semantics correction

The initial runs produced 44 Pixabay and 2 Commons
`WAVING_INTERRUPTED` events on IDLE tracks. The same issue was present in the
seven Phase 10.6.1 control logs. A normal idle track ending has no motion
continuity to interrupt, so interruption emission now requires a non-null
motion candidate or active-wave timestamp. Active/candidate tracks still emit
interruptions on disappearance, UNKNOWN, identity loss, reset, or stream end.
Candidate start time is preserved in the event.

Corrected rerun counts:

| Clip | `WAVING_STARTED` | `WAVING_ENDED` | `WAVING_INTERRUPTED` | Idle interruptions |
|---|---:|---:|---:|---:|
| Pixabay | 2 | 0 | 13 (11 candidates, 2 confirmed) | 0 |
| Wikimedia | 2 | 0 | 2 (both confirmed at EOF) | 0 |

This correction does not change motion thresholds or the confirmation
algorithm. It is covered by regression tests for idle finish/disappearance,
candidate interruption, confirmed-wave interruption, and candidate timestamp.

## Performance and verification

End-to-end CLI wall time (including preview) was 50.131 s for Pixabay
(12.83 source frames/s) and 10.336 s for Wikimedia (15.09 source frames/s).
MediaPipe emitted its existing `NORM_RECT`/image-dimensions warning; no causal
effect was established.

- Focused hand-motion, static/temporal gesture, perception, rule, API, and
  engine tests: **171 passed, 4 skipped**.
- Full `python -m pytest`: **332 passed, 6 skipped**.
- `python -m compileall universal_vision examples tests`: **passed**.
- CLI help and both full real-video CLI runs: **passed**.

## Limitations and conclusion

No end event was observed in real video, so real inactivity-based ending
remains unverified. Pixabay track fragmentation caused two starts during one
visual wave sequence and interruptions before inactivity could be measured.
Wikimedia provides only one short, continuously waving group clip and no
stationary start/end control. Camera motion, broad distance/orientation
invariance, and general multi-person identity remain unevaluated. No
generalized accuracy claim is justified from these samples.

**Conclusion: Partial positive validation.** Genuine repeated lateral movement
was visually identified and triggered the existing recognizer on both clips;
false starts were absent on the available stationary/ordinary-motion controls.
Positive recall, interruption robustness, real inactivity ending, and broad
real-world accuracy remain unresolved.
