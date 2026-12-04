"""State for tracking how long a boolean condition remains continuously true."""

from dataclasses import dataclass


@dataclass
class HoldState:
    started_at: float | None = None
    last_timestamp: float | None = None

    def update(self, condition: bool, timestamp: float) -> float:
        if timestamp < 0 or (self.last_timestamp is not None and timestamp < self.last_timestamp):
            raise ValueError("Timestamps must be non-negative and monotonic")
        self.last_timestamp = timestamp
        if not condition:
            self.started_at = None
            return 0.0
        if self.started_at is None:
            self.started_at = timestamp
        return timestamp - self.started_at
