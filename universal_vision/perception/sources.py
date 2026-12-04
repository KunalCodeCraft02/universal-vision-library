"""OpenCV-backed camera/video/image frame sources (OpenCV is optional)."""

from pathlib import Path
import time
from uuid import uuid4

from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.frames import Frame


def _opencv():
    try:
        import cv2
    except ImportError as exc:
        raise PerceptionError("Frame sources require the optional OpenCV dependency") from exc
    return cv2


class _CaptureSource:
    def __init__(self) -> None:
        self._capture = None
        self._index = 0
        self._last_timestamp = -1.0
        self._stream_id = f"{type(self).__name__}:{uuid4().hex}"

    def _open(self, source: object) -> None:
        cv2 = _opencv()
        self._capture = cv2.VideoCapture(source)
        if not self._capture.isOpened():
            self.close()
            raise PerceptionError(f"Could not open video source {source!r}")

    def read(self) -> Frame | None:
        if self._capture is None:
            raise PerceptionError("Frame source is not initialized")
        okay, image = self._capture.read()
        if not okay or image is None:
            if isinstance(self, OpenCVCameraSource):
                raise PerceptionError(f"Camera {self.camera_index} failed to provide a frame")
            return None
        timestamp = self._timestamp()
        if timestamp <= self._last_timestamp:
            timestamp = self._last_timestamp + 1e-6
        self._last_timestamp = timestamp
        frame = Frame(image, f"frame-{self._index:08d}", timestamp, "BGR",
                      self.__class__.__name__, self._stream_id)
        self._index += 1
        return frame

    def _timestamp(self) -> float:
        return time.monotonic()

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class OpenCVCameraSource(_CaptureSource):
    def __init__(self, camera_index: int = 0, *, width: int | None = None, height: int | None = None) -> None:
        super().__init__()
        self.camera_index = camera_index
        self.width = width
        self.height = height

    def initialize(self) -> None:
        self._open(self.camera_index)
        cv2 = _opencv()
        if self.width:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)


class VideoFileSource(_CaptureSource):
    def __init__(self, path: str | Path) -> None:
        super().__init__()
        self.path = Path(path)
        self._fps = 0.0

    def initialize(self) -> None:
        if not self.path.is_file():
            raise PerceptionError(f"Video file does not exist: {self.path}")
        self._open(str(self.path))
        self._fps = float(self._capture.get(_opencv().CAP_PROP_FPS) or 0.0)

    def _timestamp(self) -> float:
        milliseconds = float(self._capture.get(_opencv().CAP_PROP_POS_MSEC))
        candidate = milliseconds / 1000.0
        if candidate <= self._last_timestamp and self._fps > 0:
            candidate = self._index / self._fps
        return candidate


class ImageSource:
    """Single-image source; a second read returns None rather than repeating it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._frame: Frame | None = None
        self._stream_id = f"image:{uuid4().hex}"

    def initialize(self) -> None:
        image = _opencv().imread(str(self.path), _opencv().IMREAD_COLOR)
        if image is None:
            raise PerceptionError(f"Could not read image: {self.path}")
        self._frame = Frame(image, self.path.name, 0.0, "BGR", str(self.path), self._stream_id)

    def read(self) -> Frame | None:
        frame, self._frame = self._frame, None
        return frame

    def close(self) -> None:
        self._frame = None
