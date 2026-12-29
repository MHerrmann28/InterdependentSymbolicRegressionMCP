"""Tests for the fake ISR API that the test suite and the compose mock profile share."""
import threading
import uuid

import httpx2
import pytest

from server.mock_isr import FAKE_RESULT, FakeISR, QuietServer, make_handler


def _submit(fake: FakeISR) -> str:
    status, body = fake.handle("POST", "/v1/fits", {"points_ind": [[1.0], [2.0]], "points_dep": [[1.0], [3.0]]})
    assert status == 202
    return body["job_id"]


def test_jobs_stay_queued_by_default():
    fake = FakeISR()
    job_id = _submit(fake)
    status, job = fake.handle("GET", f"/v1/fits/{job_id}", None)
    assert (status, job["state"], job["result"]) == (200, "queued", None)


def test_job_completes_after_delay():
    fake = FakeISR(complete_after_s=0)
    job_id = _submit(fake)
    status, job = fake.handle("GET", f"/v1/fits/{job_id}", None)
    assert (status, job["state"]) == (200, "done")
    assert job["result"] == FAKE_RESULT
    assert job["started_at"] is not None and job["finished_at"] is not None


def test_job_id_is_uuid_hex():
    job_id = _submit(FakeISR())
    assert len(job_id) == 32
    uuid.UUID(job_id)


def test_unknown_job_is_404():
    status, body = FakeISR().handle("GET", f"/v1/fits/{uuid.uuid4().hex}", None)
    assert status == 404 and "detail" in body


@pytest.mark.parametrize("body", [None, {}, {"points_ind": [[1.0], [2.0]]}, [1, 2]])
def test_missing_points_is_422(body):
    fake = FakeISR()
    status, response = fake.handle("POST", "/v1/fits", body)
    assert status == 422 and "detail" in response
    assert fake.jobs == {}


@pytest.fixture
def served_fake():
    fake = FakeISR()
    httpd = QuietServer(("127.0.0.1", 0), make_handler(fake))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield fake, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_invalid_json_is_422(served_fake):
    fake, url = served_fake
    response = httpx2.post(f"{url}/v1/fits", content=b"{", headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.parametrize("path", ["/health", "/ready"])
def test_health_endpoints_over_http(served_fake, path):
    _, url = served_fake
    response = httpx2.get(url + path)
    assert (response.status_code, response.json()) == (200, {"status": "ok"})
