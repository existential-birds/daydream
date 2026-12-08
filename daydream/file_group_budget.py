"""Aggregate guard over all fix calls for one file group (#201)."""

from dataclasses import dataclass, field

from daydream import clock


@dataclass
class FileGroupBudget:
    """Bound one file group's wall time, from construction, and its completed fix calls.

    ``check`` enforces both between calls; ``deadline`` lets a call be cancelled mid-flight.
    """

    max_wall_seconds: float
    max_serial_items: int
    items_processed: int = field(init=False, default=0)
    # Late-bound lambda: a fake clock patched in after import still applies.
    _wall_start: float = field(init=False, default_factory=lambda: clock.monotonic())  # noqa: PLW0108

    @property
    def deadline(self) -> float:
        return self._wall_start + self.max_wall_seconds

    def remaining(self) -> float:
        return max(0.0, self.deadline - clock.monotonic())

    def elapsed_s(self) -> float:
        return clock.monotonic() - self._wall_start

    def check(self) -> str | None:
        """The exceeded ceiling's reason, items before wall time so simultaneous breaches are deterministic."""
        if self.items_processed >= self.max_serial_items:
            return "group_serial_item_limit"
        return "group_wall_budget_exceeded" if self.elapsed_s() >= self.max_wall_seconds else None

    def record_item(self) -> None:
        self.items_processed += 1
