"""How a runner API answer is handled (blocwerk-contracts docs/protocol.md, "Refusals on job-scoped calls")."""


class Unauthorized(Exception):
    """401 / 403: the key is unknown or revoked; the runner stops (exit 3)."""


class Gone(Exception):
    """404 / 410 on a job: no longer this runner's. `over`: over for good; else back in the queue (requeued)."""

    def __init__(self, message: str, over: bool = False):
        super().__init__(message)
        self.over = over


class Transient(Exception):
    """Network error, 400, 408, 409, 429, 5xx: retry later (`retry_after` seconds when the server said)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class Rejected(Exception):
    """413, 415, 422 and other 4xx: the request itself is not acceptable; sending it again does not help."""

    def __init__(self, status: int, text: str):
        super().__init__(f"{status}: {text[:500]}")
        self.status = status


class Stopped(Exception):
    """The runner is stopping (a signal) or the job was taken away while a transfer or the pipeline ran."""
