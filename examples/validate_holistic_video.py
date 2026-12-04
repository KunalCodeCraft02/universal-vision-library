"""Display and count all four MediaPipe Holistic outputs for a local video."""

import argparse
from collections import Counter

import cv2

from universal_vision.perception.adapters.mediapipe_holistic import MediaPipeHolisticBackend
from universal_vision.perception.frames import Frame
from universal_vision.debug import LANDMARK_TOPOLOGIES, fit_preview_canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="local video file path")
    parser.add_argument("--model", required=True, help="local Holistic model bundle path")
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    backend = MediaPipeHolisticBackend(args.model, output_face_blendshapes=True)
    backend.initialize()
    frame_index = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            timestamp = frame_index / fps
            frame = Frame(image, f"video-{frame_index}", timestamp, color_space="BGR", source=args.video)
            batch = backend.process_frame(frame)
            counts = Counter(item.entity_type.value for item in batch.detections)
            print(f"frame={frame_index} detections={len(batch.detections)} "
                  f"body={counts['body']} face={counts['face']} hands={counts['hand']}")

            canvas = image.copy()
            colors = {"body": (0, 200, 255), "face": (255, 180, 0), "left": (0, 255, 0), "right": (255, 0, 255)}
            for detection in batch.detections:
                box = detection.bounding_box
                if box is None:
                    continue
                p1 = (round(box.x_min * frame.width), round(box.y_min * frame.height))
                p2 = (round(box.x_max * frame.width), round(box.y_max * frame.height))
                color = colors.get(detection.label or detection.entity_type.value, (0, 255, 255))
                cv2.rectangle(canvas, p1, p2, color, 2)
                cv2.putText(canvas, detection.label or detection.entity_type.value,
                            (p1[0], max(18, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                for landmark in detection.landmarks:
                    point = (round(landmark.x * frame.width), round(landmark.y * frame.height))
                    cv2.circle(canvas, point, 1, color, -1)
                points = {landmark.name: (round(landmark.x * frame.width),
                                           round(landmark.y * frame.height))
                          for landmark in detection.landmarks}
                for first, second in LANDMARK_TOPOLOGIES.get(detection.landmark_topology or (), ()):
                    if first in points and second in points:
                        cv2.line(canvas, points[first], points[second], color, 1)
            cv2.imshow("UVL Holistic validation", fit_preview_canvas(canvas))
            frame_index += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        backend.close()
        capture.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
