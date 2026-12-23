"""The Blocwerk runner API as far as a scan runner uses it (stdlib only). The key travels only in the Authorization
header and is never logged; every call carries this process's claim token."""

import http.client
import json
import socket
import urllib.error
import urllib.parse
import urllib.request
import uuid

from .errors import Gone, Rejected, Transient, Unauthorized

CLAIM_TIMEOUT = 45  # the server holds an empty claim about 25 s
TIMEOUT = 60
CHUNK = 1 << 20
NETWORK = (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError, http.client.HTTPException)
# While only the connection is used, every OSError is the network: no route, network down, TLS, reset, timeout. Not for
# code that also touches files: a full disk is an OSError too.
LOST = (OSError, http.client.HTTPException)


def check_server(url: str, insecure_http: bool = False) -> str:
    """https, or http only to this machine (the key would travel in clear)."""
    parts = urllib.parse.urlsplit(url.rstrip("/"))
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"not a server URL: {url!r}")
    if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1") and not insecure_http:
        raise ValueError("refusing plain http to another machine: use https")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is answered as the refusal it is: following it would carry the key to wherever it points."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def problem_reason(text: str) -> str | None:
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return doc.get("reason") if isinstance(doc, dict) else None


def read(response) -> bytes:
    """The whole answer. One cut off in the middle is a network error like any other, not the end of the runner."""
    try:
        return response.read()
    except LOST as error:
        raise Transient(f"network: the answer was cut off: {error}") from None


def answer(response) -> dict | None:
    """The JSON object of a 2xx answer, None for an empty one (204). Every answer of Blocwerk is one of the two: anything
    else (a proxy's maintenance page, a sign-in page) means the server was not reached, like a lost network."""
    data = read(response)
    if not data:
        return None
    try:
        doc = json.loads(data)
    except ValueError:
        doc = None
    if not isinstance(doc, dict):
        raise Transient("network: something else answered in the server's place")
    return doc


def refusal(status: int, text: str, headers) -> Exception:
    """The exception for an answer that is not 2xx."""
    if status in (401, 403):
        return Unauthorized(f"the server refused the runner key ({status})")
    if status in (404, 410):
        return Gone(f"the job is no longer this runner's ({status})", over=status == 410 and
                    problem_reason(text) == "over")
    if status in (400, 408, 409, 429) or status >= 500:
        retry = headers.get("Retry-After") if headers else None
        return Transient(f"server answered {status}", float(retry) if retry and retry.isdigit() else None)
    return Rejected(status, text)


class Api:
    def __init__(self, server: str, key: str, opener=None):
        if not key or not key.startswith("bwr_"):
            raise ValueError("the runner key must be a bwr_ key")
        self.server, self.key = server, key
        self.token = uuid.uuid4().hex  # this process's claim token
        self.open = opener or OPENER.open

    def request(self, method: str, path: str, body=None, headers=None, timeout=TIMEOUT, length=None):
        """The open response for 2xx; raises the refusal otherwise. `body` is bytes, a file or None."""
        head = {"Authorization": f"Bearer {self.key}", "X-Blocwerk-Claim": self.token, **(headers or {})}
        if length is not None:
            head["Content-Length"] = str(length)
        request = urllib.request.Request(self.server + path, data=body, method=method, headers=head)
        try:
            return self.open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            text = read(error).decode("utf-8", "replace") if error.fp else ""
            raise refusal(error.code, text, error.headers) from None
        except LOST as error:
            raise Transient(f"network: {error}") from None

    def call(self, method: str, path: str, doc=None, timeout=TIMEOUT):
        """A JSON call: the answer's JSON, or None for an empty answer (204)."""
        body = json.dumps(doc).encode() if doc is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        with self.request(method, path, body, headers, timeout) as response:
            return answer(response)

    def hello(self, doc: dict) -> dict:
        return self.call("POST", "/api/runners/hello", doc)

    def claim(self, doc: dict) -> dict | None:
        return self.call("POST", "/api/runners/claim", doc, timeout=CLAIM_TIMEOUT)

    def progress(self, job_id: str, doc: dict) -> dict:
        return self.call("POST", f"/api/runners/jobs/{job_id}/progress", doc)

    def fail(self, job_id: str, doc: dict, timeout: float = TIMEOUT):
        return self.call("POST", f"/api/runners/jobs/{job_id}/fail", doc, timeout)

    def waiting_scans(self, ids: list[str]) -> set[str]:
        """Those of the scans that a job is waiting or running for. ValueError when the answer is not that."""
        answer = self.call("POST", "/api/runners/scans/waiting", {"scanIds": ids})
        waiting = answer.get("waiting") if isinstance(answer, dict) else None
        if not isinstance(waiting, list) or not all(isinstance(scan, str) for scan in waiting):
            raise ValueError("the server's answer names no scans")
        return {scan.lower() for scan in waiting}

    def scan_files(self, job_id: str) -> dict:
        listing = self.call("GET", f"/api/runners/jobs/{job_id}/scan")
        if listing is None or "files" not in listing:
            raise Transient("network: the answer is no scan listing")
        return listing
