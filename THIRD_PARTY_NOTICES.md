# Third-Party Notices

UVL-authored code is licensed under GNU AGPL-3.0-only. The complete license is
in the repository root `LICENSE`. These notices do not replace upstream
licenses or rights in third-party code, datasets, or model files.

## Ultralytics (optional)

- Project: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- Package selected: `ultralytics==8.4.220` (PyPI release, 2026-11-26)
- License: AGPL-3.0. Upstream copyright notices and license terms remain with
  Ultralytics; UVL did not author or copy Ultralytics source code.
- Official guidance says community AGPL code and models require the applicable
  entire project to be released under AGPL-3.0. Proprietary/private production
  use and commercial deployment require reassessment against applicable
  Ultralytics Enterprise terms. See [Ultralytics licensing](https://www.ultralytics.com/license).

## YOLO26n detection checkpoint

- Identifier: `yolo26n.pt` (YOLO26 nano object-detection checkpoint)
- Official asset release: [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
- Direct upstream asset URL:
  `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt`
- Training provenance: COCO object-detection classes, as documented in the
  [Ultralytics YOLO26 model documentation](https://docs.ultralytics.com/models/yolo26/).
- License provenance: Ultralytics states its trained YOLO models are AGPL-3.0
  by default, with Enterprise licensing available; see the upstream licensing
  page above. Do not bundle this checkpoint in UVL.
- SHA-256: not published in the reviewed upstream release metadata and not
  computed locally because no checkpoint was downloaded. The adapter accepts
  an optional SHA-256 in configuration and rejects mismatches. Record the hash
  of the exact user-provided file before operational use.
- Dataset rights: COCO annotations are CC BY 4.0. The COCO Consortium does not
  own the images; image rights follow Flickr terms. These dataset terms do not
  replace the Ultralytics model license or authorize redistribution of COCO
  image files. See [COCO terms of use](https://cocodataset.org/dataset/termsofuse.htm).

## Other providers and dependencies

- MediaPipe is an independent optional dependency/provider. Its upstream
  project is Apache-2.0; UVL does not claim authorship of MediaPipe. UVL's
  adapters are UVL-authored and are covered by the UVL license. The individual
  task model asset notices remain documented in `models/README.md`.
- MMPose is not installed or integrated by this phase. No MMPose source or
  weights are redistributed by UVL.
- The optional Ultralytics package declares dependencies including PyTorch,
  torchvision, NumPy, OpenCV, Pillow, Requests, Matplotlib, PyYAML, psutil,
  Polars, NVIDIA monitoring bindings, Ultralytics THOP, and
  `ultralytics-platform` (on Python 3.11+). The explicitly pinned packages are
  `torch==2.15.0` (BSD-style license with separately licensed components) and
  `torchvision==0.29.2` (BSD). Upstream project metadata identifies
  `ultralytics-platform` as AGPL-3.0-only and Ultralytics THOP as AGPL-3.0;
  NumPy as BSD family; Matplotlib as PSF; OpenCV-Python packaging scripts as
  MIT and OpenCV as Apache-2.0; Pillow as MIT-CMU; Requests as Apache-2.0;
  psutil as BSD-3-Clause; Polars as MIT; and NVIDIA ML Python bindings as BSD.
  OpenCV wheels also carry third-party binary notices (including FFmpeg LGPL
  and, for non-headless builds, Qt LGPL). Exact transitive versions were not
  resolved in this workspace because package-index access failed; review the
  installed-package license inventory before redistributing a bundled
  environment.
- The PyPI wheel metadata SHA-256 for `ultralytics-8.4.220-py3-none-any.whl`
  is `c5368c14600e043781354b8223b53d8ff5fcd65b350c843188203c29e39b0b06`.
  This verifies the package artifact identity, not the model checkpoint.
