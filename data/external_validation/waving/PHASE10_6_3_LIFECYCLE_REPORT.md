# Phase 10.6.3 — Waving lifecycle and tracking continuity

**Run date:** 2026-12-04

**Result:** **Lifecycle validation successful with limitations**

**Real-video `WAVING_ENDED` status:** **Not validated**

This phase audited the current recognizer, the unchanged Phase 10.6.2 video
assets, and all four Phase 10.6.2 JSONL outputs. No videos were downloaded,
modified, or overwritten; no new model inference was run. Existing source and
license information remains in [ASSET_MANIFEST.md](./ASSET_MANIFEST.md).
Phase 10.6.2 results are preserved in [VALIDATION_REPORT.md](./VALIDATION_REPORT.md).

## Implementation findings and corrections

The recognizer uses source timestamps, and its default thresholds remain 3
direction reversals, 0.5 palm widths, a 1.5-second observation window, a
0.5-second maximum observation gap, and a 0.75-second inactivity timeout.

Two lifecycle defects were reproduced and corrected:

1. A normal `WAVING_ENDED` cleared the active timestamp but retained the old
   candidate timestamp. A later `finish()` could then emit
   `WAVING_INTERRUPTED` for that already-ended activation. Normal end now clears
   the candidate timestamp along with the active motion history.
2. `PerceptionManager.reset_stream()` saved interruption events but returned
   nothing, while `Vision.reset_stream()` relies on that return value to route
   events through callbacks. The manager now returns the combined temporal
   recognizer events.

The event audit also found that a first threshold-crossing motion candidate
could have a candidate timestamp while its result still reported `IDLE` until
the first reversal. Candidate observations now report `COLLECTING_MOTION`;
this makes result state consistent with candidate interruption semantics.
Recognition thresholds and hysteresis were not changed.

## Existing real-video JSONL audit

The four original Phase 10.6.2 files and snapshots were parsed without changing
them:

| File | Snapshots | Starts | Ends | Interruptions |
|---|---:|---:|---:|---:|
| Initial Pixabay | 429 | 2 | 0 | 46 |
| Corrected Pixabay | 429 | 2 | 0 | 13 |
| Initial Wikimedia | 613 | 2 | 0 | 4 |
| Corrected Wikimedia | 613 | 2 | 0 | 2 |

The initial files contain 44 Pixabay and 2 Wikimedia interruptions with no
motion candidate or confirmed activation. The corrected outputs contain no
interruption lacking a candidate timestamp: Pixabay has 11 pending-candidate
interruptions and 2 confirmed-wave interruptions; Wikimedia has 2 confirmed
wave interruptions. Some Phase 10.6.2 snapshots label candidate-only tracks
`IDLE`; the current result-state correction reports those candidates as
`COLLECTING_MOTION`.

All records parsed as JSON. Event names matched their payload event types,
timestamps matched, identity fields were present, and every start met the
configured reversal and amplitude criteria. Candidate/confirmation timestamps
were ordered correctly. No corrected log contained duplicate starts, an end
without a start, or a confirmed interruption whose start timestamp disagreed
with its matching start. Confirmed starts were followed only by their
track-matched interruption, not by an end. The two corrected JSONLs are
[Pixabay](./pixabay_woman_waving.temporal-motion-phase10_6_2-post-fix.jsonl)
and
[Wikimedia](./wikimedia_handwave_example.temporal-motion-phase10_6_2-post-fix.jsonl);
the initial files remain separately available alongside them.

### `WAVING_STARTED`

Pixabay's visually observed wave spans approximately 1.2–3.6 seconds.

| Track | Candidate start | Confirmation/event | First three reversals | Amplitude |
|---|---:|---:|---|---:|
| `track-00000012` | 1.840 s | 2.200 s | 2.000, 2.080, 2.200 s | 1.128 palm widths |
| `track-00000014` | 2.920 s | 3.320 s | 3.080, 3.200, 3.320 s | 1.246 palm widths |

Both events were emitted once and met the three-reversal criterion.
`track-00000012` was observed from 1.72–2.68 s and interrupted at 2.72 s.
`track-00000014` appeared at 2.84 s, was observed through 3.52 s, and was
interrupted at 3.56 s. Contact-sheet inspection shows the same visible person
and waving hand across the short observation gap and through both track
intervals. Tracking fragmentation is a plausible explanation for the two
starts. The existing IDs do not prove physical identity, so the tracks were
not merged or deduplicated.

The Commons clip shows three people waving through its 5.2-second duration.
The tracker supplied four persistent hand IDs. `track-00000002` started at
1.400 s (candidate 0.133 s; reversals at 0.333, 0.833, 1.400 s; amplitude
4.695 palm widths). `track-00000004` started at 1.900 s (candidate 0.333 s;
reversals at 0.900, 1.400, 1.900 s; amplitude 5.657 palm widths). Each start
was emitted once. The other two tracks remained IDLE with no reversals. The
four IDs remain independent; the available output does not reliably map each
ID to a particular person, and the detector did not confirm every visibly
waving hand.

Each video uses a distinct stream ID. The recognizer does not share state
between streams or tracking IDs; the JSONL records contain no cross-stream
events. No identity inference was made based on handedness, proximity, or
movement similarity.

## `WAVING_ENDED` and interruption behavior

Neither real-video JSONL contains `WAVING_ENDED`. On Pixabay, the confirmed
tracks lose observations during ongoing visible motion. On Commons, both
confirmed tracks remain active through the final frame, and the stream ends at
5.167 s. Neither asset provides reliable observations of the same confirmed
hand through a post-wave stationary interval. Real-video inactivity ending
therefore remains outstanding; no end event was fabricated.

Deterministic tests cover reliable same-track inactivity, exact event/end
timestamps and duration, one-shot end delivery, and no end from one early
stationary observation. The synthetic lifecycle emits one start at 0.400 s
(candidate 0.100 s), then one end at 1.200 s with wave start 0.100 s and
source-time duration 1.100 s. Further inactivity and `finish()` do not emit
another event.

UNKNOWN observations, hand disappearance, tracking replacement, excessive
gaps, stream termination, and explicit reset interrupt pending or confirmed
motion instead of ending it. Tests verify a confirmed wave interrupted by
UNKNOWN or a large gap has no end timestamp/duration and that a replacement
tracking ID starts with fresh history. Other tests verify:

- Idle finish, idle disappearance, and idle reset emit no interruption.
- Pending candidate interruption retains its candidate timestamp.
- Confirmed interruption retains its original wave start timestamp.
- A stationary second hand does not inherit or end another hand's activation.
- New motion on another tracking ID needs its own fresh reversal history.
- Public stream reset returns interruption events for callback dispatch.
- An interrupted activation cannot generate a delayed `WAVING_ENDED`.

## Verification

- Focused temporal, static/temporal hand gesture, perception/tracking, rule,
  public API, engine, raised-hand, and pose-action tests: **239 passed,
  5 skipped**.
- Focused temporal hand-motion module: **22 passed**.
- Full suite: **339 passed, 6 skipped**.
- `.\.venv\Scripts\python.exe -m compileall universal_vision examples tests`:
  **passed**.

The original end-to-end inference timings, not rerun in this phase, were
50.131 s for Pixabay and 10.336 s for Wikimedia; see the Phase 10.6.2 report.
No new models or dependencies were downloaded or installed.

## Conclusion and remaining limitations

**Lifecycle validation successful with limitations.** Synthetic tests now
verify one-shot start/end behavior, source-time duration, interruption,
recovery, tracking/stream isolation, and reset callback routing. Existing
real-video logs demonstrate starts and correctly scoped interruptions on
visually waving footage, but do not validate real inactivity-based ending.
Pixabay tracker fragmentation prevents cross-ID identity certainty. The
Commons output tracks four hands among three visibly waving people but
confirms motion on only two tracks. These examples do not establish broad
real-world accuracy or readiness to claim general multi-person reliability.
