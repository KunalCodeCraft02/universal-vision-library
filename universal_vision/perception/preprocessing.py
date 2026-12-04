"""Explicit image color and size normalization before detector invocation."""

from dataclasses import dataclass

from universal_vision.perception.frames import Frame


@dataclass(frozen=True)
class FramePreprocessor:
    target_size: tuple[int, int] | None = None
    output_color_space: str = "RGB"

    def __post_init__(self) -> None:
        if self.output_color_space not in {"RGB", "BGR", "GRAY"}:
            raise ValueError("output_color_space must be RGB, BGR, or GRAY")
        if self.target_size is not None and min(self.target_size) <= 0:
            raise ValueError("target_size dimensions must be positive")

    def process(self, frame: Frame) -> Frame:
        image = frame.image
        color = frame.color_space
        if color != self.output_color_space:
            if {color, self.output_color_space} == {"BGR", "RGB"}:
                image = image[..., ::-1].copy()
            elif "GRAY" in {color, self.output_color_space}:
                image = self._convert_gray(image, color, self.output_color_space)
            else:
                raise ValueError(f"Unsupported color conversion: {color} to {self.output_color_space}")
        if self.target_size is not None and (image.shape[1], image.shape[0]) != self.target_size:
            try:
                import cv2
            except ImportError as exc:
                raise RuntimeError("OpenCV is required when target_size preprocessing is configured") from exc
            image = cv2.resize(image, self.target_size)
        return Frame(image=image, frame_id=frame.frame_id, timestamp=frame.timestamp,
                     color_space=self.output_color_space, source=frame.source)

    @staticmethod
    def _convert_gray(image: object, source: str, target: str) -> object:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for grayscale color conversion") from exc
        if source == "GRAY" and target != "GRAY":
            code = cv2.COLOR_GRAY2RGB if target == "RGB" else cv2.COLOR_GRAY2BGR
        elif target == "GRAY":
            code = cv2.COLOR_RGB2GRAY if source == "RGB" else cv2.COLOR_BGR2GRAY
        else:
            raise ValueError(f"Unsupported color conversion: {source} to {target}")
        return cv2.cvtColor(image, code)
