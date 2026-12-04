"""CPU benchmark for optional debug overlay rendering (no camera or models needed).

Run with: python scripts/benchmark_debug_cpu.py --iterations 500
"""
import argparse
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from universal_vision.debug import DebugSnapshot, DebugVisualizer
from universal_vision.perception.frames import Frame
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Landmark, Observation
from universal_vision.scene.scene_state import SceneState


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    frame = Frame(np.zeros((args.height, args.width, 3), dtype=np.uint8), "benchmark", 1.0)
    entity = Entity(entity_id="person_1", tracking_id="person_1", entity_type=EntityType.BODY, label="person")
    observation = Observation(entity_id=entity.entity_id, timestamp=1.0, source="body", confidence=.98,
        bounding_box=BoundingBox(x_min=.2, y_min=.1, x_max=.8, y_max=.95),
        landmarks=tuple(Landmark(name=f"landmark_{i}", x=.2 + .6 * (i % 5) / 5,
                                 y=.2 + .6 * (i // 5) / 5) for i in range(33)))
    scene = SceneState(frame_id="benchmark", timestamp=1.0, entities=(entity,), observations=(observation,))
    snapshot = DebugSnapshot(True, (("body", True),), scene, ("Rule: benchmark", "Condition 1: PASS"), (), 30.0, 8.0)
    visualizer = DebugVisualizer()
    for _ in range(min(10, args.iterations)):
        visualizer.render(frame, snapshot)  # warm OpenCV and exclude import/setup cost
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        visualizer.render(frame, snapshot)
        samples.append((time.perf_counter() - started) * 1000)
    print(f"CPU overlay benchmark: {args.width}x{args.height}, {args.iterations} iterations")
    print(f"mean={statistics.mean(samples):.3f} ms  p50={statistics.median(samples):.3f} ms  "
          f"p95={sorted(samples)[int(.95 * (len(samples) - 1))]:.3f} ms  "
          f"throughput={1000 / statistics.mean(samples):.1f} renders/s")


if __name__ == "__main__":
    main()
