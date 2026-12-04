# UVL V1 developer-preview readiness report

**Audit date:** 2026-12-04

**Related audit:** [V1 baseline audit](V1_AUDIT_REPORT.md)

## Conclusion

The Phase 11.0 audit and its local remediation checks are complete. Packaging,
clean core/editable/development installs, the full local test suite, byte
compilation, and documentation links all passed on Windows with Python 3.11.9.
The version remains `0.1.0`, the minimum remains Python 3.11, and the software
license remains AGPL-3.0-only.

**Hosted CI passed, but formal release readiness remains pending.** The
[GitHub Actions run](https://github.com/KunalCodeCraft02/universal-vision-library/actions/runs/47375690988)
completed successfully on December 4, 2026, for commit `854779f`. All eight
Windows/Linux Python 3.11-3.14 matrix jobs and the source/wheel distribution
build passed. This closes the hosted CI verification gate only; it does not
establish broad recognition accuracy, optional native model/provider
integration, GUI/webcam quick-start behavior, or end-to-end inference
performance. Formal maintainer release approval is still outstanding.

No recognition algorithm, provider behavior, top-level public export, model
asset, or real-world accuracy claim changed in this phase.

## Changes and audit findings

| Baseline finding | Disposition |
|---|---|
| M-1: `dev` omitted NumPy used by tests | Added NumPy and build tooling to the `dev` extra. A clean `.[dev]` environment installed and ran the full suite. |
| M-2: no automated CI | Added [CI workflow](../.github/workflows/ci.yml) for tests, compile checks, import smoke checks, and package builds. Hosted execution passed in the [December 4, 2026 run](https://github.com/KunalCodeCraft02/universal-vision-library/actions/runs/47375690988). |
| M-3: installation/first-use guidance fragmented | Added installation, quick-start, troubleshooting, and development guides; linked them from the README and examples index. |
| M-4: distribution contents not governed | Added `MANIFEST.in`; verified sdist documentation/examples/notices and absence of tests, local data, models, and validation assets. Added third-party notices to wheel licensing metadata. |
| M-5: deprecated license metadata | Changed metadata to SPDX `AGPL-3.0-only` and explicit license files. Corrected isolated build emitted no deprecated-license warning. |
| L-1: scene callback/API maturity unclear | Documented `preview(on_scene=...)`, its GUI/synchronous behavior, the headless `start()` boundary, and advanced/experimental API surfaces. |

Audit counts before remediation: **0 critical, 0 high, 5 medium, 1 low**.
All six findings have local code/documentation dispositions. The hosted CI
gate is now complete; remaining release gates are listed below.

## Hosted CI results

The workflow run completed successfully on **December 4, 2026**, testing
commit [`854779f`](https://github.com/KunalCodeCraft02/universal-vision-library/commit/854779fc36e75a58397e35564f194b29a22f37a2).
All eight Python 3.11, 3.12, 3.13, and 3.14 test jobs passed across
`ubuntu-latest` and `windows-latest`. Each matrix job ran pytest, byte
compilation, and an installed-import smoke check. The separate source and
wheel distribution build also passed. See the [complete workflow run](https://github.com/KunalCodeCraft02/universal-vision-library/actions/runs/47375690988).

The workflow does not download model weights. Passing CI therefore does not
mean optional MediaPipe/Holistic/Ultralytics model integrations were tested.
The six local skips requiring model assets remain as described below.

## Package and installation evidence

Built from a sanitized temporary source tree so repository-local data,
virtual environments, and generated files could not enter the artifacts.

| Check | Result |
|---|---|
| Source distribution | Built successfully; 126 archive entries. Includes documentation, examples, `models/README.md`, `LICENSE`, and `THIRD_PARTY_NOTICES.md`. |
| Wheel | Built successfully; 68 files. Includes UVL modules and both license files. Metadata reports `AGPL-3.0-only`. |
| Excluded content | Confirmed neither artifact contains tests, `data/`, `models-local/`, model weights, videos, validation JSONL, or virtual environments. |
| Clean core wheel install | Installed in a new Python 3.11 environment; import and version smoke checks passed. OpenCV, MediaPipe, PyTorch, torchvision, and Ultralytics remained unloaded. |
| Optional dependency failure | A core-only image-source initialization reported the explicit missing-OpenCV error rather than silently succeeding. |
| Editable install | Installed in a separate clean environment and imported outside the checkout. |
| Development extra | Installed in a separate clean environment; NumPy, pytest, and build tooling were available. The full suite passed from this environment. |
| Dependency consistency | `pip check` passed for core wheel, editable, and development environments. |

The build and install environments were temporary. Existing `.venv` and
`.venv-yolo` environments were not installed into, upgraded, or otherwise
modified. No model or validation video was downloaded.

## Developer documentation and examples

Added:

- [Installation](installation.md): core versus optional provider dependencies,
  local model assets, and local language-model requirements.
- [Quick start](quick-start.md) and [runnable example](../examples/quick_start.py):
  explicit hand rule, local video/model paths, static and temporal gesture
  opt-ins, rule event callback, and standardized scene callback.
- [Troubleshooting](troubleshooting.md): optional dependencies, models,
  unsupported rules, callbacks, headless operation, and motion limitations.
- [Development/testing](development.md): test, compile, build, and CI commands.
- [Public API guide](public-api.md): scene callback semantics and distinctions
  between documented public, advanced extension, and experimental surfaces.

The quick-start CLI help and equivalent configuration creation/explanation
smoke checks passed. The GUI preview was not run in this verification pass.
All local Markdown links in the README, docs, and examples index resolved.

## Test and verification results

| Validation | Result |
|---|---|
| Focused public API and temporal hand-motion tests | **42 passed** |
| Full suite, existing Windows/Python 3.11.9 environment | **339 passed, 6 skipped** |
| Full suite, clean `.[dev]` environment | **339 passed, 6 skipped** |
| `compileall universal_vision examples tests` | Passed |
| Distribution build/content inspection | Passed |
| Quick-start CLI/configuration smoke checks | Passed |
| Markdown local-link scan | 18 files checked; no broken targets |
| `pip check` | Passed in all three clean install environments |

The six skipped tests require explicitly supplied local model assets:

- MediaPipe Hand, Face, Pose, and Object models: four skips.
- MediaPipe Holistic bundle: one skip.
- Ultralytics YOLO26n checkpoint: one skip.

CI is configured for Python 3.11, 3.12, 3.13, and 3.14 on Ubuntu and Windows,
plus a distribution-build job on Ubuntu/Python 3.11. All eight matrix jobs and
the distribution build passed in the hosted run linked above. The local
environment remains Windows/Python 3.11.9; hosted results are separate from
optional model integration coverage.

## Performance, optional providers, and accuracy limits

No end-to-end inference latency, throughput, or memory benchmark was run for
Phase 11.0. The test-suite duration is not a vision-performance measurement.
The project does not claim that optional native providers or their local model
weights work on every target machine based on these packaging checks.

The Phase 10.6.3 evidence remains unchanged: visually observed waving clips
produced positive starts, but no real-video `WAVING_ENDED` from reliable
inactivity was observed; Pixabay tracking fragmented, and tracking IDs were
not merged. See [temporal hand motion](temporal-hand-motion.md) and its linked
local validation report for the existing evidence and limits. These findings
do not establish broad real-world waving accuracy.

## GitHub Actions runtime warning

The successful run logs warn that `actions/checkout@v4` and
`actions/setup-python@v5` target Node.js 20 and were forced to run on Node.js
24. GitHub's [September 23, 2026 retirement notice](https://github.blog/changelog/2026-09-23-node-20-is-no-longer-available-in-github-actions/)
confirms Node 20 is no longer available on runners and directs workflow
maintainers to action versions supporting Node 24.

The upstream [checkout v6.0.0 release](https://github.com/actions/checkout/releases/tag/v6.0.0)
and [setup-python v6.0.0 release](https://github.com/actions/setup-python/releases/tag/v6.0.0)
document Node 24 support and a minimum Actions runner version of v2.327.1.
Checkout v6 additionally documents a v2.329.0 requirement only for accessing
persisted credentials from Docker container actions; this workflow does not
use container actions. This makes a targeted action-major update a reasonable
follow-up, but no workflow dependency was changed in this documentation
phase. The existing run passed despite the warnings; update and rerun CI in a
separate focused change.

## Remaining release gates

1. Evaluate broad real-world recognition accuracy using representative,
   appropriately labeled data.
2. Validate the GUI/webcam quick-start path on a supported environment.
3. Perform additional optional native model/provider integration validation.
4. Complete end-to-end inference performance benchmarking.
5. In a separate workflow-maintenance change, update Node 20-targeting action
   versions to Node 24-compatible releases and rerun hosted CI.
6. Obtain formal maintainer approval before any version bump, tag, or
   publication.

**Disposition:** local developer-preview audit and remediation checks passed;
hosted CI and the distribution build passed. UVL remains a **Developer
Preview**; formal V1 release readiness is still pending the remaining gates
and maintainer review.
