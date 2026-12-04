# Phase 10.6.2 waving validation asset manifest

Validation assets are kept locally under `data/external_validation/waving/`.
They are not UVL model/data releases and must not be committed or redistributed
with the project. Their licenses do not change UVL's AGPL-3.0 software license.

## Pixabay

- **Title:** Woman, waving, videoconference
- **Creator:** SYG_Anime
- **Source:** <https://pixabay.com/videos/woman-waving-videoconference-130648/>
- **License:** Pixabay Content License
- **License summary:** <https://pixabay.com/service/license-summary/>
- **Attribution:** The license summary says attribution is not required; source
  and creator are recorded here for provenance.
- **Local file:** `pixabay_woman_waving.mp4`
- **Obtained:** This file was already present in the workspace when Phase 10.6.2
  began; it was not downloaded again or overwritten.
- **SHA-256:** `7398ecca51dff5a2f03f469f291d3849055ec13e1b796ca88e55aef5b077ce3c`

## Wikimedia Commons

- **Title:** HandWaveExample.webm
- **Author:** NMu11er
- **Source:** <https://commons.wikimedia.org/wiki/File:HandWaveExample.webm>
- **Original file URL:**
  <https://upload.wikimedia.org/wikipedia/commons/5/58/HandWaveExample.webm>
- **License:** Creative Commons Attribution-ShareAlike 4.0 International
- **License URL:** <https://creativecommons.org/licenses/by-sa/4.0/>
- **Attribution:** NMu11er, “HandWaveExample.webm”, Wikimedia Commons,
  <https://commons.wikimedia.org/wiki/File:HandWaveExample.webm>, licensed
  under CC BY-SA 4.0. No edits to the source video were made.
- **Local file:** `wikimedia_handwave_example.webm`
- **Obtained:** Downloaded during Phase 10.6.2 from the original-file URL above.
- **SHA-256:** `4be68b156d3281f5c4c2a777c75060479635eb75486b704f183a70c5db08972e`
- **Commons SHA-1 cross-check:** `39dd25d9f15a1fe391106dd569eac8d86e5ad91b`

## Validation status

Both files are processed only for local validation. Per-video inference results
and outputs are recorded in the accompanying Phase 10.6.2 report and JSONL
diagnostics.
