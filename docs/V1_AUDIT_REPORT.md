# UVL V1 developer-preview audit

**Audit date:** 2026-12-04

**Scope:** package metadata and distribution, public exports/API, provider
boundaries, model handling, rules/events, examples, tests, documentation,
licensing, and CI. This is the pre-remediation audit; subsequent work and
verification are recorded in `V1_RELEASE_READINESS_REPORT.md`.

## Summary

| Severity | Findings |
|---|---:|
| Critical | 0 |
| High | 0 |
| Medium | 5 |
| Low | 1 |

No correctness defect was found in the deterministic rule or recognition
components during this inventory. The reported Phase 10.6.3 lifecycle result
remains limited: real inactivity-based waving termination is not validated.
The core import is lightweight, and no new recognition feature is required
for this release-readiness work.

## Findings

### Medium

**M-1 — The development extra is insufficient for the test suite.**

`[project.optional-dependencies].dev` declares pytest but not NumPy, while
multiple test modules import NumPy at module load (including hand features,
perception, preview, public API, and engine tests). A clean `.[dev]` setup
cannot collect the full suite without an additional dependency.

**M-2 — No automated CI workflow exists.**

The project has no `.github/workflows` directory. Python-version compatibility,
the core test suite, compile checks, and package builds are not automatically
verified on pushes or pull requests.

**M-3 — Installation and first-use guidance is fragmented.**

The README offers only `pip install .` and does not link to model setup or the
local instruction compiler guide. The default vision workflow requires an
optional perception runtime and explicit local model assets; natural-language
compilation also requires a local llama.cpp server and GGUF. The README has no
quick start, and no dedicated installation or troubleshooting guide explains
these separate requirements.

**M-4 — Distribution contents are not explicitly governed.**

Package discovery limits the baseline wheel to `universal_vision` modules and
the inspected wheel did not contain local models, video, datasets, or JSONL
logs. However, the wheel omitted `THIRD_PARTY_NOTICES.md`, and the repository
has no `MANIFEST.in` policy ensuring that the source distribution includes
developer documentation/notices while excluding local environments and
validation assets.

**M-5 — SPDX license metadata uses a deprecated TOML form.**

The baseline wheel correctly reported project version `0.1.0`, Python
`>=3.11`, and `AGPL-3.0-only`, and included `LICENSE`. The isolated wheel build
warned that the table-form `project.license` is deprecated and will no longer
be supported after 2027-02-18 by current setuptools. The license itself and
third-party notices are accurate; this finding concerns metadata format and
distribution inclusion, not a license change.

### Low

**L-1 — Public API scene access needs a discoverable example.**

`Vision.preview(on_scene=...)` exposes `SceneState` callbacks, and the exported
low-level `VisionEngine.process(frame)` returns a scene and events. The public
API guide does not show scene inspection or clarify that preview uses an OpenCV
GUI. The quick-start should use the existing supported callback without
implying that `Vision.start()` supplies scenes.

## Evidence and boundaries

- The project version is consistently `0.1.0` in `pyproject.toml`,
  `universal_vision.__version__`, and the inspected baseline wheel.
- `requires-python` is `>=3.11`; the local UVL environment is Python 3.11.9.
  The existing metadata does not declare an upper bound or a tested-version
  matrix.
- Runtime requirements are limited to Pydantic. `perception`, `holistic`, and
  `yolo` are separate extras; YOLO pins match the existing isolated
  `.venv-yolo` versions. Real YOLO checkpoint inference is not claimed.
- Importing `universal_vision` did not import OpenCV, MediaPipe, PyTorch,
  torchvision, or Ultralytics. Adapters validate explicit local model paths
  and do not download model weights.
- Public top-level exports are explicit. `VisionConfig`, `Vision`, scene
  contracts, and `VisionEngine` are exported; provider protocol and manager
  extension classes remain in implementation submodules and should be
  documented as advanced rather than implying every internal module is a
  stable top-level API.
- The MediaPipe model manifest and the external waving-video manifest preserve
  model/asset provenance. The Commons video retains CC BY-SA 4.0 attribution.
  These local assets are not required by the Python package.
- The latest pre-audit full test result was **339 passed, 6 skipped**. This
  audit did not infer model compatibility or real-world recognition accuracy
  from import tests or synthetic tests.

## Audit disposition

Address M-1 through M-5 and L-1 with narrow packaging, CI, and documentation
changes. Keep the existing recognition behavior, public top-level exports,
provider boundaries, version, Python minimum, and AGPL-3.0-only licensing
unchanged. Validate source and wheel contents directly before considering a
developer preview.
