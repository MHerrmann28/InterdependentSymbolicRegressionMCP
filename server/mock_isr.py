"""
A fake ISR fit-function API, standard library only.

It mirrors the real API's routes and response shapes (GET /health, GET /ready, POST /v1/fits,
GET /v1/fits/{job_id}) and serves two purposes:
  * the test suite runs it in-process and steers it through its attributes (see tests/conftest.py);
  * the compose mock override runs it as the `isr-fitfunc` service, so the stack can be tried
    without the ISR image and its model weights:  python server/mock_isr.py

Environment (standalone only): MOCK_HOST (default 0.0.0.0), MOCK_PORT (8000), and
MOCK_COMPLETE_AFTER_S (3): seconds after which a submitted job is reported as done.
"""
import json
import logging
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logger = logging.getLogger("mock_isr")

# What a finished job's `result` looks like (shape of the real API's FitResponse).
FAKE_RESULT: dict = {
    "combined": {"f": "x", "g": "f + x", "nrmse": 0.0},
    "mcts": {"f": "x", "g": "f + x", "nrmse": 0.0},
    "rollout": {"f": "x", "g": "f + x", "nrmse": 0.0},
}

# Marker for a request body that was not valid JSON.
INVALID_JSON = object()


class FakeISR:
    """
    In-process stand-in for the ISR API. Tests steer it through `override` and `delay_s` and
    inspect what was sent in `requests`. With complete_after_s=None jobs stay queued forever;
    otherwise a job is reported as done once that many seconds have passed since it was created.
    """

    def __init__(self, url: str = "", complete_after_s: float | None = None):
        self.url = url
        self.complete_after_s = complete_after_s
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.jobs: dict[str, dict] = {}                        # job_id -> body served by GET /v1/fits/{id}
        self.requests: list[tuple[str, str, Any]] = []         # (method, path, json body) in arrival order
        self.override: tuple[int, dict | bytes] | None = None  # if set, the response to every request
        self.delay_s: float = 0.0                              # wait before answering, to provoke timeouts

    def handle(self, method: str, path: str, body: Any) -> tuple[int, dict | bytes]:
        self.requests.append((method, path, body))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.override is not None:
            return self.override

        if method == "GET" and path in ("/health", "/ready"):
            return 200, {"status": "ok"}
        if method == "POST" and path == "/v1/fits":
            return self._create(body)
        if method == "GET" and path.startswith("/v1/fits/"):
            return self._get(path.removeprefix("/v1/fits/"))
        return 404, {"detail": "Not Found"}

    def _create(self, body: Any) -> tuple[int, dict]:
        if not isinstance(body, dict) or not {"points_ind", "points_dep"} <= body.keys():
            return 422, {"detail": "body must be a JSON object with points_ind and points_dep"}
        job_id = uuid.uuid4().hex
        with self._lock:
            self.jobs[job_id] = {"job_id": job_id, "state": "queued", "created_at": time.time(),
                                 "started_at": None, "finished_at": None, "result": None, "error": None}
        return 202, {"job_id": job_id, "state": "queued"}

    def _get(self, job_id: str) -> tuple[int, dict]:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return 404, {"detail": "Unknown or expired job_id"}
            if (self.complete_after_s is not None and job["state"] == "queued"
                    and time.time() - job["created_at"] >= self.complete_after_s):
                job.update(state="done", started_at=job["created_at"], finished_at=time.time(),
                           result=FAKE_RESULT)
            return 200, dict(job)


def make_handler(fake: FakeISR) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output quiet
            pass

        def _respond(self, method: str):
            length = int(self.headers.get("Content-Length") or 0)
            body = None
            if length:
                try:
                    body = json.loads(self.rfile.read(length))
                except ValueError:
                    body = INVALID_JSON
            if body is INVALID_JSON:
                status, payload = 422, {"detail": "request body is not valid JSON"}
            else:
                status, payload = fake.handle(method, self.path, body)
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._respond("GET")

        def do_POST(self):
            self._respond("POST")

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that timed out closes the socket before a delayed reply: not an error here.
        pass


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.getenv("MOCK_HOST", "0.0.0.0")
    port = int(os.getenv("MOCK_PORT", "8000"))
    fake = FakeISR(complete_after_s=float(os.getenv("MOCK_COMPLETE_AFTER_S", "3")))
    httpd = QuietServer((host, port), make_handler(fake))
    logger.info("Mock ISR listening on http://%s:%s (jobs finish after %ss)", host, port, fake.complete_after_s)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
