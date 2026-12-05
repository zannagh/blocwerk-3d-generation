"""An event that is set when any of its events is: the runner stops, or the server took the job away."""

import time


class Either:
    def __init__(self, *events):
        self.events = events

    def is_set(self) -> bool:
        return any(event.is_set() for event in self.events)

    def wait(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while not self.is_set() and time.monotonic() < end:
            self.events[0].wait(min(1.0, max(0.0, end - time.monotonic())))
        return self.is_set()
