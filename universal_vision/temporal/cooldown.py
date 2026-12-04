"""Deterministic event cooldown gate."""

from dataclasses import dataclass


@dataclass
class Cooldown:
    duration_seconds: float
    last_triggered_at: float | None = None

    def __post_init__(self) -> None:
        if self.duration_seconds < 0:
            raise ValueError("Cooldown duration must be non-negative")

    def allows(self, timestamp: float) -> bool:
        if timestamp < 0 or (self.last_triggered_at is not None and timestamp < self.last_triggered_at):
            raise ValueError("Timestamps must be non-negative and monotonic")
        return self.last_triggered_at is None or timestamp - self.last_triggered_at >= self.duration_seconds

    def trigger(self, timestamp: float) -> None:
        if not self.allows(timestamp):
            raise ValueError("Cooldown is active")
        self.last_triggered_at = timestamp
