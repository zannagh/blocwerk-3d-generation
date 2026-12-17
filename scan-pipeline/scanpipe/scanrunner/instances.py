"""The Blocwerk instances this runner serves (for example blocwerk.example and staging.blocwerk.example), each with its
own key, and whose turn it is to be asked for a job. Every instance gets its turn in order; one that fails is left
out for a while (back-off) without holding up the others, and one that refuses its key is dropped."""

import logging
import random
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from . import api as runner_api
from .errors import Gone, Rejected, Transient, Unauthorized

log = logging.getLogger("scan-runner")
BACKOFF_MAX = 300.0


@dataclass
class Instance:
    name: str  # the host, for logs and the work folder
    api: runner_api.Api
    greeted: bool = False
    failures: int = 0
    next_try: float = 0.0
    dropped: bool = False
    hello: dict = field(default_factory=dict)

    def __repr__(self):  # never the key
        return f"Instance({self.name})"


def parse_spec(spec: str) -> tuple[str, Path]:
    """URL=KEYFILE"""
    url, sep, key_file = spec.rpartition("=")
    if not sep or not url or not key_file:
        raise ValueError(f"--instance takes URL=KEYFILE, not {spec!r}")
    return url, Path(key_file).expanduser()


def read_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    if not key.startswith("bwr_"):
        raise ValueError(f"{path} holds no runner key (bwr_...)")
    return key


def make(specs: list[str], insecure_http: bool = False, opener=None) -> list[Instance]:
    found, names = [], set()
    for spec in specs:
        url, key_file = parse_spec(spec)
        server = runner_api.check_server(url, insecure_http)
        parts = urllib.parse.urlsplit(server)
        name = re.sub(r"[^A-Za-z0-9.-]", "_", parts.netloc + parts.path)
        if name in names:
            raise ValueError(f"{server} is given twice")
        names.add(name)
        found.append(Instance(name, runner_api.Api(server, read_key(key_file), opener)))
    if not found:
        raise ValueError("give at least one --instance URL=KEYFILE")
    return found


class Rotation:
    """Whose turn it is: round robin over the instances that are not backing off or dropped."""

    def __init__(self, instances: list[Instance], hello_body: dict, clock=time.monotonic):
        self.instances, self.hello_body, self.clock = instances, hello_body, clock
        self.turn = 0

    def live(self) -> list[Instance]:
        return [i for i in self.instances if not i.dropped]

    def next(self) -> Instance | None:
        """The next instance whose back-off is over, or None (then wait_hint says how long)."""
        now = self.clock()
        count = len(self.instances)
        for step in range(count):
            instance = self.instances[(self.turn + step) % count]
            if not instance.dropped and instance.next_try <= now:
                self.turn = (self.turn + step + 1) % count  # the one after it goes first next time
                return instance
        return None

    def wait_hint(self) -> float:
        times = [i.next_try for i in self.live()]
        return max(1.0, min(times) - self.clock()) if times else 0.0

    def claim(self, instance: Instance, body: dict) -> dict | None:
        """Says hello when needed and asks for a job; failures put the instance on back-off or drop it."""
        try:
            if not instance.greeted:
                instance.hello = instance.api.hello(self.hello_body) or {}
                instance.greeted = True
                log.info("%s: connected as %s", instance.name, instance.hello.get("name"))
            claim = instance.api.claim(body)
            instance.failures = 0
            return claim
        except Unauthorized:
            log.error("%s refused the runner key; no longer asking it", instance.name)
            instance.dropped = True
        except (Transient, Gone, Rejected) as error:
            self.failed(instance, error)
        return None

    def failed(self, instance: Instance, error):
        instance.failures += 1
        instance.greeted = False  # say hello again after reconnecting
        delay = min(BACKOFF_MAX, 2.0 ** instance.failures) * random.uniform(0.8, 1.2)
        instance.next_try = self.clock() + max(delay, getattr(error, "retry_after", None) or 0)
        log.warning("%s: %s; asking again in %.0f s", instance.name, error, instance.next_try - self.clock())
