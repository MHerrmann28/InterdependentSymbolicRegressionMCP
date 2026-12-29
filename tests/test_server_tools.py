"""Tests for the tool methods of SymbolicRegressionServer, called directly against the fake ISR API."""
import uuid

import pytest

import server.isr_server as isr_module
from tests.conftest import EXAMPLE_FILE


# ------------------------------------------------------------------ check_isr_ready

def test_check_ready_reports_ready(isr_server):
    result = isr_server.check_isr_ready()
    assert result == {"ready": True, "body": {"status": "ok"}, "status_code": 200}


def test_check_ready_reports_http_error(isr_server, fake_isr):
    fake_isr.override = (503, {"detail": "warming up"})
    result = isr_server.check_isr_ready()
    assert result["ready"] is False
    assert result["error"] == "http_error"
    assert result["status_code"] == 503


def test_check_ready_reports_unreachable_server(make_server):
    server = make_server("http://127.0.0.1:1")   # nothing listens on port 1
    result = server.check_isr_ready()
    assert result["ready"] is False
    assert result["error"] == "unreachable"


def test_check_ready_reports_timeout(isr_server, fake_isr, monkeypatch):
    monkeypatch.setattr(isr_module, "REQUEST_TIMEOUT_S", 0.2)
    fake_isr.delay_s = 1.0
    result = isr_server.check_isr_ready()
    assert result["ready"] is False
    assert result["error"] == "timeout"


def test_trailing_slash_in_api_url_is_ignored(fake_isr, make_server):
    server = make_server(fake_isr.url + "/")
    server.check_isr_ready()
    assert fake_isr.requests[-1][1] == "/ready"   # not "//ready"


# ------------------------------------------------------------------ submit

def test_submit_by_points_sends_api_layout(isr_server, fake_isr):
    result = isr_server.submit_regression_by_points([1, 2], [3, 4], [5], [6])

    assert fake_isr.requests == [
        ("POST", "/v1/fits", {"points_ind": [[1.0, 2.0], [3.0, 4.0]], "points_dep": [[5.0], [6.0]]}),
    ]
    assert result["job_id"] in fake_isr.jobs
    assert result["job_status"] == "queued"
    assert result["status_code"] == 202


@pytest.mark.parametrize("X_0, y_0", [
    pytest.param([1, 2], [1], id="length-mismatch"),
    pytest.param([], [], id="empty"),
    pytest.param([float("nan")], [1], id="nan"),
])
def test_submit_by_points_rejects_invalid_input_without_calling_api(isr_server, fake_isr, X_0, y_0):
    result = isr_server.submit_regression_by_points(X_0, y_0, [5], [6])
    assert result["error"] == "invalid_input"
    assert fake_isr.requests == []


def test_submit_by_path_loads_the_file(isr_server, fake_isr):
    # isr_server's data directory is example_data/, so the bare file name is enough.
    result = isr_server.submit_regression_by_path(EXAMPLE_FILE.name)

    assert result["job_status"] == "queued"
    payload = fake_isr.requests[-1][2]
    assert [len(v) for v in payload["points_ind"] + payload["points_dep"]] == [20, 20, 20, 20]


def test_submit_by_path_reports_missing_file(isr_server, fake_isr):
    result = isr_server.submit_regression_by_path("nope.json")
    assert result["error"] == "invalid_input"
    assert fake_isr.requests == []


@pytest.mark.parametrize("body", [
    pytest.param({"state": "queued"}, id="no-job-id"),
    pytest.param(b"[1, 2]", id="json-list"),
    pytest.param(b"not json", id="not-json"),
])
def test_submit_reports_invalid_response_body(isr_server, fake_isr, body):
    fake_isr.override = (202, body)
    result = isr_server.submit_regression_by_points([1], [2], [3], [4])
    assert result["error"] == "invalid_body"
    assert isr_server.jobs == {}


def test_submit_reports_http_error(isr_server, fake_isr):
    fake_isr.override = (500, b"internal error")
    result = isr_server.submit_regression_by_points([1], [2], [3], [4])
    assert result == {"error": "http_error", "detail": "internal error", "status_code": 500}


# ------------------------------------------------------------------ get_job_status / list_jobs

def test_get_job_status_returns_result(isr_server, fake_isr):
    job_id = isr_server.submit_regression_by_points([1], [2], [3], [4])["job_id"]
    fake_isr.jobs[job_id] = {"job_id": job_id, "state": "done", "result": ["x", "2*x"]}

    result = isr_server.get_job_status(job_id)

    assert result["job_status"] == "done"
    assert result["body"]["result"] == ["x", "2*x"]
    assert fake_isr.requests[-1][1] == f"/v1/fits/{job_id}"


@pytest.mark.parametrize("job_id", [uuid.uuid4().hex, str(uuid.uuid4())], ids=["hex", "dashed"])
def test_job_id_reaches_the_api_unchanged(isr_server, fake_isr, job_id):
    # Both UUID spellings are accepted, and neither is rewritten (ids used to lose their dashes).
    fake_isr.jobs[job_id] = {"job_id": job_id, "state": "queued"}
    assert isr_server.get_job_status(job_id)["job_status"] == "queued"
    assert fake_isr.requests[-1][1] == f"/v1/fits/{job_id}"


def test_get_job_status_rejects_invalid_id(isr_server, fake_isr):
    result = isr_server.get_job_status("not-a-uuid")
    assert result["error"] == "invalid_job_id"
    assert fake_isr.requests == []


def test_get_job_status_reports_unknown_job(isr_server):
    result = isr_server.get_job_status(str(uuid.uuid4()))
    assert result["error"] == "http_error"
    assert result["status_code"] == 404


def test_list_jobs_holds_latest_known_state(isr_server, fake_isr):
    job_id = isr_server.submit_regression_by_points([1], [2], [3], [4])["job_id"]
    assert isr_server.list_jobs()[job_id]["state"] == "queued"

    fake_isr.jobs[job_id] = {"job_id": job_id, "state": "done"}
    isr_server.get_job_status(job_id)
    assert isr_server.list_jobs()[job_id]["state"] == "done"
