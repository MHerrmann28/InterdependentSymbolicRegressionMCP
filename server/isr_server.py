import logging
import os
import uuid
from pathlib import Path
from typing import Any

import httpx2
from mcp.server.mcpserver import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

import utils.response_handling as rh
from utils.configure_logging import configure_logging
from utils.sample_loader import SampleLoader, validate_samples
from utils.connection_handling import transport_from_env, http_options_from_env


# Hardcoded instead of __name__: run as a script this module is "__main__",
# which would fall outside the "server" logger tree set up by configure_logging.
logger = logging.getLogger("server.isr_server")

REQUEST_TIMEOUT_S = 5.0
MAX_ERROR_DETAIL_CHARS = 500


def tool(func):
    """Mark a method as an MCP tool."""
    func._is_mcp_tool = True
    return func


class SymbolicRegressionServer:
    def __init__(self):
        configure_logging()
        self.server = MCPServer("InterdependentSymbolicRegression")
        # job_id -> last response body the ISR API returned for that job
        self.jobs: dict[str, dict] = {}
        self.api_url: str = os.getenv("ISR_API_URL", "http://isr-fitfunc:8000").rstrip("/")
        # submit_regression_by_path may only read files inside this directory; unset disables the tool.
        data_dir = os.getenv("ISR_DATA_DIR")
        self.data_dir: Path | None = Path(data_dir).resolve() if data_dir else None

        self._register_tools()
        # Only served by the HTTP transport, e.g. for container health checks.
        self.server.custom_route("/health", methods=["GET"])(self._health)

    def _register_tools(self):
        for name in dir(self):
            method = getattr(self, name)
            if callable(method) and getattr(method, "_is_mcp_tool", False):
                self.server.tool()(method)

    def run(self):
        """Serve over the transport chosen by MCP_TRANSPORT."""
        transport = transport_from_env()
        if transport == "stdio":
            self.server.run("stdio")
        else:
            options = http_options_from_env()
            logger.info("Serving MCP over HTTP at http://%s:%s/mcp (allowed hosts: %s)",
                        options["host"], options["port"],
                        ", ".join(options["transport_security"].allowed_hosts))
            self.server.run("streamable-http", **options)

    @staticmethod
    async def _health(request: Request) -> JSONResponse:
        """Liveness of this MCP server (not of the ISR API: use the check_isr_ready tool for that)."""
        return JSONResponse({"status": "ok"})

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _validate_job_id(job_id: str) -> str:
        """Ensure job_id is a UUID. Returns it unchanged so it matches the API's format."""
        try:
            uuid.UUID(job_id)
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"Invalid job_id: {job_id!r}") from None
        return job_id

    def _resolve_data_path(self, path: str) -> Path:
        """
        Resolve path (relative to the data directory, or absolute) and ensure it lies inside the data directory.
        Symlinks and ".." are resolved first, so neither can point outside it. Raises PermissionError otherwise.
        """
        if self.data_dir is None:
            raise PermissionError("Reading files is disabled: set ISR_DATA_DIR to the directory holding the samples")
        resolved = (self.data_dir / path).resolve()   # an absolute path replaces data_dir in the join
        if not resolved.is_relative_to(self.data_dir):
            raise PermissionError(f"{path!r} is outside the data directory")
        return resolved

    def _request(self, method: str, path: str, **kwargs) -> tuple[httpx2.Response | None, dict | None]:
        """
        Send a request to the ISR API.
        Returns (response, None) on a 2xx response, otherwise (None, error_fields), where
        error_fields holds the error, detail and status_code arguments of the rh.create_*_error_response functions.
        """
        url = f"{self.api_url}{path}"
        try:
            with httpx2.Client(timeout=REQUEST_TIMEOUT_S) as client:
                response = client.request(method, url, **kwargs)
        except httpx2.TimeoutException:
            logger.warning("%s %s timed out after %ss", method, url, REQUEST_TIMEOUT_S)
            return None, {"error": "timeout",
                          "detail": f"ISR server at {url} did not respond within {REQUEST_TIMEOUT_S}s"}
        except httpx2.RequestError as e:
            logger.warning("%s %s failed: %s", method, url, e)
            return None, {"error": "unreachable", "detail": str(e)}

        if not response.is_success:
            logger.warning("%s %s returned HTTP %s", method, url, response.status_code)
            return None, {"error": "http_error",
                          "detail": response.text[:MAX_ERROR_DETAIL_CHARS],
                          "status_code": response.status_code}
        return response, None

    @staticmethod
    def _json_object(response: httpx2.Response) -> dict | None:
        """Return the response body if it is a JSON object, else None."""
        try:
            body = response.json()
        except ValueError:
            return None
        return body if isinstance(body, dict) else None

    def _submit_regression(self,
                           X_0: list[float],
                           y_0: list[float],
                           X_1: list[float],
                           y_1: list[float]) -> dict:
        payload = {
            "points_ind": [X_0, y_0],
            "points_dep": [X_1, y_1],
        }
        response, error = self._request("POST", "/v1/fits", json=payload)
        if error:
            return rh.create_submit_error_response(**error)

        body = self._json_object(response)
        job_id = body.get("job_id") if body else None
        if not job_id:
            return rh.create_submit_error_response(error="invalid_body",
                                                   detail="ISR server returned a body without a job_id",
                                                   status_code=response.status_code)

        job_id = str(job_id)
        job_state = body.get("state")
        self.jobs[job_id] = body
        logger.info("Submitted job %s (state: %s)", job_id, job_state)
        return rh.create_submit_success_response(job_id=job_id, job_status=job_state,
                                                 status_code=response.status_code)

    # ------------------------------------------------------------------ tools

    @tool
    def check_isr_ready(self) -> dict:
        """
        Check whether the ISR fit-function server is reachable and ready to accept jobs.
        Returns "ready" (bool), plus the server's response body on success or "error"/"detail" on failure.
        """
        response, error = self._request("GET", "/ready")
        if error:
            return rh.create_ready_error_response(**error)

        try:
            body: Any = response.json()
        except ValueError:
            body = response.text
        return rh.create_ready_success_response(body=body, status_code=response.status_code)

    @tool
    def submit_regression_by_points(self,
                                    X_0: list[float],
                                    y_0: list[float],
                                    X_1: list[float],
                                    y_1: list[float]) -> dict:
        """
        Start an interdependent symbolic regression run on the given sample points and return its job id.
        X_0/y_0 are samples of the independent function, X_1/y_1 samples of the dependent function.
        Each pair must have equal length (the two pairs may differ); all values must be finite numbers.
        Poll the result with get_job_status.
        """
        try:
            samples = validate_samples(X_0, y_0, X_1, y_1, source="the arguments")
        except ValueError as e:
            return rh.create_submit_error_response(error="invalid_input", detail=str(e))
        return self._submit_regression(*samples)

    @tool
    def submit_regression_by_path(self, path: str) -> dict:
        """
        Start an interdependent symbolic regression run on sample points loaded from a file and return its job id.
        The path is relative to the server's data directory; files outside it cannot be read.
        Supported formats: .json, .jsonl/.ndjson, .npy, .npz, .csv/.tsv, .txt, .pt/.pth/.bin,
        holding X0, y0, X1, y1 or points_ind = [X0, y0], points_dep = [X1, y1].
        Poll the result with get_job_status.
        """
        try:
            resolved = self._resolve_data_path(path)
        except PermissionError as e:
            logger.warning("Refused to read %r: %s", path, e)
            return rh.create_submit_error_response(error="forbidden_path", detail=str(e))

        try:
            samples = SampleLoader(str(resolved)).load()
        except (OSError, ValueError, ImportError, NotImplementedError) as e:
            return rh.create_submit_error_response(error="invalid_input", detail=str(e))
        return self._submit_regression(*samples)

    @tool
    def get_job_status(self, job_id: str) -> dict:
        """Return the status, and once finished the result, of a submitted regression job."""
        try:
            job_id = self._validate_job_id(job_id)
        except ValueError as e:
            return rh.create_job_status_error_response(
                job_id=job_id, job_status="unknown", error="invalid_job_id", detail=str(e))

        response, error = self._request("GET", f"/v1/fits/{job_id}")
        if error:
            return rh.create_job_status_error_response(job_id=job_id, job_status="unknown", **error)

        body = self._json_object(response)
        if body is None:
            return rh.create_job_status_error_response(job_id=job_id,
                                                       job_status="unknown",
                                                       error="invalid_body",
                                                       detail="ISR server returned an invalid body",
                                                       status_code=response.status_code)

        job_state = body.get("state")
        self.jobs[job_id] = body
        logger.info("Job %s status: %s", job_id, job_state)
        return rh.create_job_status_success_response(job_id=job_id,
                                                     job_status=job_state,
                                                     status_code=response.status_code,
                                                     body=body)

    @tool
    def list_jobs(self) -> dict:
        """
        List all jobs submitted or queried through this server, mapped to the last response the ISR server sent for each.
        These are cached snapshots: call get_job_status for a job's current state.
        """
        return self.jobs


if __name__ == "__main__":
    SymbolicRegressionServer().run()
