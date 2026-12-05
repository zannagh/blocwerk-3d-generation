"""The lease heartbeat: a progress call every `interval` seconds (the lease is 5 min) with what the job does now.
When the server takes the job away (404, 410, a refused key) `lost` is set and the job stops; network trouble is
retried at the next beat, and so is anything unexpected: the heartbeat stops only with the job."""

import logging
import threading

from .errors import Gone, Transient, Unauthorized

log = logging.getLogger("scan-runner")


class Heartbeat:
    def __init__(self, api, job_id: str, describe, interval: float = 30.0):
        """`describe()` returns the progress body ({stage, fraction, detail})."""
        self.api, self.job_id, self.describe, self.interval = api, job_id, describe, interval
        self.lost = threading.Event()
        self.over = False
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="heartbeat", daemon=True)

    def beat(self):
        try:
            self.api.progress(self.job_id, self.describe())
        except Gone as error:
            self.over = error.over
            self.lost.set()
        except Unauthorized:
            self.lost.set()
        except Transient as error:
            log.warning("progress not delivered (%s); trying again at the next beat", error)
        except Exception:  # a beat that breaks must not end the beating: the lease would run out
            log.exception("progress failed; trying again at the next beat")

    def loop(self):
        while not self.stopping.is_set() and not self.lost.is_set():
            self.beat()
            self.stopping.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopping.set()
        self.thread.join(timeout=self.interval + 5)
