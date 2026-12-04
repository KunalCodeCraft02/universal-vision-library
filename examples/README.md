# Runnable public API examples

These scripts are executable workflows; inference requires local model assets and
the local llama.cpp server unless the example uses an explicit rule. See
`models/README.md` and `docs/local-instruction-compiler.md` before running.

Start with `docs/quick-start.md` and the runnable hand/video walkthrough:

1. `python examples/quick_start.py path/to/video.mp4 --model path/to/hand_landmarker.task` - explicit hand rule, scene callback, static and temporal hand-gesture overlays.
2. `python examples/webcam_quick_start.py --camera 0` - bounded live hand detection, scene/event callbacks, and GUI preview using the existing local hand model.
3. `python examples/basic_hands.py` - natural-language hand detection and decorator callback.
4. `python examples/explicit_rule.py` - explicit rule without the language model.
5. `python examples/video_input.py path/to/video.mp4` - video file input.
6. `python examples/image_preview.py path/to/image.jpg` - single image and visualization.
7. `python examples/config_and_debug.py --config vision-settings.json` - debug, save, and reload configuration.
8. `python examples/multiple_modules.py` - one explicit rule requiring hand and face adapters.
9. `python examples/validate_perception_video.py path/to/video.mp4 --module hands` - local video with topology-aware hand/body landmark overlays and per-frame inference.
10. `python examples/validate_holistic_video.py path/to/video.mp4 --model models-local/holistic/holistic_landmarker.task` - Holistic's body, face, left-hand, and right-hand landmarks with per-frame entity counts.
11. `python examples/raised_hand_recognition.py path/to/video.mp4 --model models/pose_landmarker_lite.task --jsonl output.jsonl` - explicit local pose model, raised-hand preview, and optional per-person results.
12. `python examples/temporal_hand_gestures.py path/to/video.mp4 --model models/hand_landmarker.task --jsonl output.jsonl` - debounced temporal hand gesture preview and optional snapshots/events JSONL.
13. `python examples/temporal_hand_motion.py path/to/video.mp4 --model models/hand_landmarker.task --jsonl output.jsonl` - opt-in lateral waving preview and motion/event JSONL.

The preview scripts require local model assets and a GUI-capable OpenCV
installation; CI does not download models or run interactive previews.
Raised-hand results use deterministic, frame-local wrist-to-shoulder geometry;
no labelled-video accuracy evaluation was run. Temporal gesture recognition
covers only PEACE_SIGN, POINTING, and OPEN_PALM and has no labelled accuracy
evaluation. The real-video evidence for lateral waving and its lifecycle
limitations are documented in [temporal hand motion](../docs/temporal-hand-motion.md).
Closed fists, pinch, movement gestures other than the documented lateral-wave
recognizer, eye state, and person-object interaction remain unsupported;
unsupported requests raise public API exceptions.

For optional engine-level visualization, pass `debug_callback(image, snapshot)`
to `VisionEngine`. It receives a copied OpenCV overlay and a `DebugSnapshot` on
a bounded background worker; slow rendering/callbacks may skip intermediate
frames. `engine.debug_output` provides the latest text report without enabling
visualization. The overlay needs the optional perception dependencies installed.
