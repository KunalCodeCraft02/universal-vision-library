"""Run one local instruction against a webcam using downloaded MediaPipe models."""

import os
from pathlib import Path

from universal_vision.ai.provider import LocalLLMProvider
from universal_vision.core.engine import VisionEngine
from universal_vision.events.models import VisionEvent
from universal_vision.perception.adapters.mediapipe_tasks import (
    MediaPipeFaceLandmarker,
    MediaPipeHandLandmarker,
    MediaPipeObjectDetector,
    MediaPipePoseLandmarker,
)
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.sources import OpenCVCameraSource


def log_event(event: VisionEvent) -> None:
    print(f"{event.timestamp:.3f}s {event.name}: entities={event.entity_ids}")


def main() -> None:
    model_root = Path(os.environ.get("UVL_MODEL_DIR", "models-local"))
    manager = PerceptionManager()
    # Registering adapters exposes capabilities but does not load their models.
    # The compiled instruction selects and initializes only required adapters.
    manager.register(MediaPipeHandLandmarker(model_root / "hand" / "hand_landmarker.task"))
    manager.register(MediaPipeFaceLandmarker(model_root / "face" / "face_landmarker.task"))
    manager.register(MediaPipePoseLandmarker(model_root / "pose" / "pose_landmarker_lite.task"))
    manager.register(MediaPipeObjectDetector(model_root / "object" / "efficientdet_lite0_int8.tflite"))

    engine = VisionEngine(
        "Detect visible hands",
        perception_manager=manager,
        provider=LocalLLMProvider(),
        frame_source=OpenCVCameraSource(camera_index=0),
        processing_hz=15,
    )
    engine.register_callback("console", log_event)
    try:
        print("Selected backends:", engine.prepare())
        print("Press Ctrl+C to stop.")
        engine.run()
    except KeyboardInterrupt:
        print("Stopping webcam pipeline.")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
