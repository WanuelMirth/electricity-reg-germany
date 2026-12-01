"""Create/update one serverless evaluation workflow after Git sync. Never starts it."""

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


def job_settings(repo_url: str, commit: str, uc_prefix: str, results_volume: str) -> dict:
    """One pinned-revision job, with independent CPU/ICL tasks and a final report."""
    base = dependencies("requirements.txt")
    tasks = []
    for stage, environment, timeout, parents in (
        ("preflight", "cpu", 600, ()),
        ("cpu", "cpu", 28800, ("preflight",)),
        ("icl", "icl", 129600, ("preflight",)),
        ("leaderboard", "cpu", 1800, ("cpu", "icl")),
    ):
        task = {
            "task_key": stage,
            "environment_key": environment,
            "max_retries": 0,
            "timeout_seconds": timeout,
            "spark_python_task": {
                "python_file": "scripts/databricks/run_training.py",
                "source": "GIT",
                "parameters": [
                    "--stage",
                    stage,
                    "--run-id",
                    "{{job.run_id}}",
                    "--commit",
                    commit,
                    "--uc-prefix",
                    uc_prefix,
                    "--results-volume",
                    results_volume,
                ],
            },
        }
        if parents:
            task["depends_on"] = [{"task_key": parent} for parent in parents]
        tasks.append(task)
    return {
        "name": "electricity-demand-evaluation",
        "description": "Frozen 2023 settings, final 2024 evaluation. Start with Run now.",
        "tags": {"managed_by": MANAGED_BY, "split": "test_2024", "git_commit": commit},
        "max_concurrent_runs": 1,
        "timeout_seconds": 144000,
        "queue": {"enabled": False},
        "git_source": {"git_url": repo_url, "git_provider": "gitHub", "git_commit": commit},
        "environments": [
            {
                "environment_key": "cpu",
                "spec": {
                    "environment_version": "5",
                    "dependencies": base,
                },
            },
            {
                "environment_key": "icl",
                "spec": {
                    "environment_version": "5",
                    "dependencies": base + dependencies("requirements-icl.txt"),
                },
            },
        ],
        "tasks": tasks,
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
    uc_prefix = os.environ["MLFLOW_UC_PREFIX"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\.", uc_prefix):
        raise ValueError("MLFLOW_UC_PREFIX must be catalog.schema. including the final dot")
    repository = os.environ["GITHUB_REPOSITORY"]
    commit = os.environ["SYNCED_COMMIT"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GITHUB_REPOSITORY must be owner/repository")
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("SYNCED_COMMIT must be a full Git commit SHA")
    volume = "/Volumes/" + uc_prefix.rstrip(".").replace(".", "/") + "/electricity_results"
    settings = job_settings(f"https://github.com/{repository}.git", commit, uc_prefix, volume)
    job_id, action = api.upsert(settings)
    message = f"{action} [electricity-demand-evaluation]({api.host}/#job/{job_id})"
    print(message)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as output:
            output.write(f"- {message} (manual Run now; no training started).\n")


if __name__ == "__main__":
    main()
