"""Helpers for background index jobs."""
import time


JOBS = "/api/v1/documents/index-jobs"


def status(client, auth, job_id, course_id=1):
    return client.get(f"{JOBS}/{job_id}", headers=auth, params={"course_id": course_id})


def wait_done(client, auth, job_id, course_id=1, timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = status(client, auth, job_id, course_id).json()
        if body["status"] not in ("queued", "processing"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")
