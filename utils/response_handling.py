from typing import Any


def create_body_response_field(body: Any) -> dict:
    return {"body": body}


def create_error_response_field(error: str, detail: str) -> dict:
    return {"error": error, "detail": detail}


def create_status_code_response_field(status_code: int | None) -> dict:
    if status_code is not None:
        return {"status_code": status_code}
    else:
        return {}


def create_ready_response_field(ready: bool) -> dict:
    return {"ready": ready}


def create_job_status_response_field(job_status: str | None, job_id: str) -> dict:
    return {"job_status": job_status, "job_id": job_id}


def create_ready_error_response(error: str, detail: str, status_code: int | None = None) -> dict:
    response = create_error_response_field(error=error, detail=detail)
    response |= create_ready_response_field(ready=False)
    response |= create_status_code_response_field(status_code=status_code)
    return response


def create_ready_success_response(body: Any, status_code: int | None = None) -> dict:
    response = create_body_response_field(body=body)
    response |= create_ready_response_field(ready=True)
    response |= create_status_code_response_field(status_code=status_code)
    return response


def create_job_status_error_response(job_id: str, job_status: str | None, error: str, detail: str, status_code: int | None = None) -> dict:
    response = create_error_response_field(error=error, detail=detail)
    response |= create_job_status_response_field(job_status=job_status, job_id=job_id)
    response |= create_status_code_response_field(status_code=status_code)
    return response


def create_job_status_success_response(job_id: str, job_status: str | None, body: Any, status_code: int | None = None) -> dict:
    response = create_body_response_field(body=body)
    response |= create_job_status_response_field(job_status=job_status, job_id=job_id)
    response |= create_status_code_response_field(status_code=status_code)
    return response


def create_submit_error_response(error: str, detail: str, status_code: int | None = None) -> dict:
    response = create_error_response_field(error=error, detail=detail)
    response |= create_status_code_response_field(status_code=status_code)
    return response


def create_submit_success_response(job_id: str, job_status: str | None, status_code: int | None = None) -> dict:
    response = create_job_status_response_field(job_status=job_status, job_id=job_id)
    response |= create_status_code_response_field(status_code=status_code)
    return response
