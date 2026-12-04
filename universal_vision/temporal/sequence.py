"""Progress tracker for an explicitly ordered sequence of named states."""

from dataclasses import dataclass


@dataclass
class SequenceState:
    steps: tuple[str, ...]
    next_step: int = 0
    last_timestamp: float | None = None

    def __post_init__(self) -> None:
        if not self.steps or any(not step for step in self.steps):
            raise ValueError("A sequence requires non-empty step names")

    @property
    def complete(self) -> bool:
        return self.next_step == len(self.steps)

    def observe(self, event_name: str, timestamp: float) -> bool:
        if timestamp < 0 or (self.last_timestamp is not None and timestamp < self.last_timestamp):
            raise ValueError("Timestamps must be non-negative and monotonic")
        self.last_timestamp = timestamp
        if not self.complete and event_name == self.steps[self.next_step]:
            self.next_step += 1
        return self.complete

    def reset(self) -> None:
        self.next_step = 0
        self.last_timestamp = None
