"""A Blocwerk server as far as a scan runner sees it, on localhost, for the runner tests: one process-scan job,
its bundle and scan files (Range answered with 206), progress, fail and the result upload. Records every call."""

import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

KEY = "bwr_test"
JOB = "1b0c0000-0000-4000-8000-000000000002"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def zipped(files: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class State:
    def __init__(self, bundle: dict, scan: dict, scan_id: str):
        self.bundle = zipped(bundle)
        self.scan, self.scan_id = scan, scan_id
        self.claims = 1  # how many times a claim answers with the job
        self.calls, self.results, self.fails, self.progress = [], [], [], []
        self.answers = {}  # path -> list of status codes to answer first (then the normal answer)
        self.cut = {}  # file name -> bytes to send before dropping the connection, once
        self.cut_calls = {}  # path -> status of an answer to drop in the middle, once
        self.pages = {}  # path -> bodies to answer with 200 first, as something between the runner and Blocwerk does
        self.corrupt = {}  # file name -> other bytes to send instead, once
        self.ranges = []  # (file name, first byte asked for)
        self.waiting, self.asked = [], []  # scans with a job, and the questions about it
        self.listing_override = None  # a scan listing to answer instead of the right one

    def claim(self) -> dict:
        return {"jobId": JOB, "kind": "process-scan", "quality": "draft", "leaseSeconds": 300,
                "bundleBytes": len(self.bundle), "bundleSha256": sha(self.bundle), "captureId": self.scan_id}


class Handler(BaseHTTPRequestHandler):
    state: State = None

    def log_message(self, *args):
        pass

    def reply(self, status: int, body: bytes = b"", kind="application/json", headers=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def file(self, name: str, data: bytes):
        data = self.state.corrupt.pop(name, data)
        start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
        self.state.ranges.append((name, start))
        cut = self.state.cut.pop(name, None)
        status = 206 if start else 200
        self.send_response(status)
        self.send_header("Content-Length", str(len(data) - start))
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.end_headers()
        self.wfile.write(data[start:cut] if cut else data[start:])
        if cut:
            self.close_connection = True

    def answer_first(self) -> bool:
        cut = self.state.cut_calls.pop(self.path, None)
        if cut:
            self.send_response(cut)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"job')
            self.close_connection = True
            return True
        if self.state.pages.get(self.path):
            self.body()
            self.reply(200, self.state.pages[self.path].pop(0), kind="text/html")
            return True
        queued = self.state.answers.get(self.path)
        if queued:
            status = queued.pop(0)
            body = json.dumps({"reason": "over"}).encode() if status == 410 else b"{}"
            headers = {"Retry-After": "0", **({"Location": "/leak"} if 300 <= status < 400 else {})}
            self.reply(status, body, headers=headers)
            return True
        return False

    def body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def handle_call(self, method: str):
        self.state.calls.append((method, self.path))
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.reply(401)
        if self.answer_first():
            return None
        return getattr(self, "route_" + method.lower())()

    def route_post(self):
        data, base = self.body(), f"/api/runners/jobs/{JOB}"
        if self.path == "/api/runners/hello":
            return self.reply(200, json.dumps({"runnerId": "r1", "name": "gpu-host", "pollSeconds": 25}).encode())
        if self.path == "/api/runners/claim":
            if self.state.claims <= 0:
                return self.reply(204)
            self.state.claims -= 1
            return self.reply(200, json.dumps(self.state.claim()).encode())
        if self.path == "/api/runners/scans/waiting":
            self.state.asked.append(json.loads(data)["scanIds"])
            return self.reply(200, json.dumps({"waiting": self.state.waiting}).encode())
        if self.path == f"{base}/progress":
            self.state.progress.append(json.loads(data))
            return self.reply(200, b'{"cancel": false, "leaseSeconds": 300}')
        if self.path == f"{base}/fail":
            self.state.fails.append(json.loads(data))
            return self.reply(200, b'{"ok": true}')
        return self.reply(404)

    def route_get(self):
        base = f"/api/runners/jobs/{JOB}"
        if self.path == f"{base}/bundle":
            return self.file("bundle", self.state.bundle)
        if self.path == f"{base}/scan":
            manifest = self.state.scan["manifest.json"]
            listing = {"scanId": self.state.scan_id, "manifestBytes": len(manifest), "manifestSha256": sha(manifest),
                       "files": [{"name": n, "bytes": len(d), "sha256": sha(d)} for n, d in self.state.scan.items()
                                 if n != "manifest.json"]}
            return self.reply(200, json.dumps(self.state.listing_override or listing).encode())
        if self.path == f"{base}/scan/manifest":
            return self.file("manifest.json", self.state.scan["manifest.json"])
        name = unquote(self.path.removeprefix(f"{base}/scan/files/"))
        if name in self.state.scan and name != "manifest.json":
            return self.file(name, self.state.scan[name])
        return self.reply(404)

    def route_put(self):
        if self.path == f"/api/runners/jobs/{JOB}/result":
            self.state.results.append(self.body())
            return self.reply(200, b'{"ok": true}')
        return self.reply(404)

    def do_POST(self):
        self.handle_call("POST")

    def do_GET(self):
        self.handle_call("GET")

    def do_PUT(self):
        self.handle_call("PUT")


class FakeServer:
    def __init__(self, state: State):
        handler = type("Bound", (Handler,), {"state": state})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
