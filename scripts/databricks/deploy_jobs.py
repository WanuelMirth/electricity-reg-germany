"""Create/update four serverless jobs after Git sync. Never starts training."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

CONFIG_DIR = Path(__file__).resolve().parent
FAMILIES = ("baselines", "autoregressive", "trees", "icl")
MANAGED_BY = "electricity-github-actions"


def dependencies(filename: str) -> list[str]:
    """Read one pip dependency per line; no recursive requirements or pip options."""
    return [
        line.strip()
        for line in (CONFIG_DIR / filename).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def job_settings(family: str, repo: str, uc_prefix: str) -> dict:
    """Describe a manually triggered job calling the existing model runner."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family}")
    packages = dependencies("requirements.txt")
    if family == "icl":
        packages += dependencies("requirements-icl.txt")
    return {
        "name": f"electricity-demand-{family}",
        "description": "Managed by GitHub Actions on main merges. Use Run now to execute.",
        "tags": {"managed_by": MANAGED_BY, "model_family": family},
        "max_concurrent_runs": 1,
        "timeout_seconds": 7200,
        "queue": {"enabled": True},
        "environments": [
            {
                "environment_key": "training",
                "spec": {"environment_version": "5", "dependencies": packages},
            }
        ],
        "tasks": [
            {
                "task_key": f"run_{family}",
                "environment_key": "training",
                "max_retries": 0,
                "timeout_seconds": 7200,
                "spark_python_task": {
                    "python_file": f"{repo}/scripts/databricks/run_training.py",
                    "source": "WORKSPACE",
                    "parameters": ["--family", family, "--uc-prefix", uc_prefix],
                },
            }
        ],
    }


class DatabricksAPI:
    def __init__(self, host: str, token: str):
        parsed = urlsplit(host)
        if parsed.scheme != "https" or not parsed.netloc or parsed.path not in ("", "/"):
            raise ValueError("DATABRICKS_HOST must be an HTTPS workspace URL without a path")
        self.host = host.rstrip("/")
        self.token = token

    def request(self, method: str, endpoint: str, body: dict | None = None) -> dict:
        request = Request(
            self.host + endpoint,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as error:
            # Avoid printing headers or any credentials in CI logs.
            raise RuntimeError(f"Databricks {method} {endpoint}: HTTP {error.code}") from None

    def upsert(self, settings: dict) -> tuple[int, str]:
        matches = []
        query = {"name": settings["name"], "limit": 100}
        while True:
            page = self.request("GET", "/api/2.2/jobs/list?" + urlencode(query))
            matches.extend(page.get("jobs", []))
            if not page.get("next_page_token"):
                break
            query["page_token"] = page["next_page_token"]
        if len(matches) > 1:
            raise ValueError(f"Multiple jobs named {settings['name']}; resolve duplicates first")
        if matches:
            existing = matches[0]
            if existing.get("settings", {}).get("tags", {}).get("managed_by") != MANAGED_BY:
                raise ValueError(f"Refusing to overwrite an unmanaged job: {settings['name']}")
            job_id = existing["job_id"]
            self.request(
                "POST",
                "/api/2.2/jobs/reset",
                {
                    "job_id": job_id,
                    "new_settings": settings,
                },
            )
            return job_id, "Updated"
        created = self.request("POST", "/api/2.2/jobs/create", settings)
        return created["job_id"], "Created"


def main() -> None:
    api = DatabricksAPI(os.environ["DATABRICKS_HOST"], os.environ["DATABRICKS_TOKEN"])
    repo = os.environ["GIT_FOLDER_PATH"].rstrip("/")
    uc_prefix = os.environ["MLFLOW_UC_PREFIX"]
    if not repo.startswith("/Workspace/") or ".." in Path(repo).parts:
        raise ValueError("GIT_FOLDER_PATH must be an absolute /Workspace/... path")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\.", uc_prefix):
        raise ValueError("MLFLOW_UC_PREFIX must be catalog.schema. including the final dot")

    for family in FAMILIES:
        job_id, action = api.upsert(job_settings(family, repo, uc_prefix))
        message = f"{action} [electricity-demand-{family}]({api.host}/#job/{job_id})"
        print(message)
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a") as output:
                output.write(f"- {message}\n")


if __name__ == "__main__":
    main()
