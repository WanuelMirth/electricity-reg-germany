# Preserve the earlier test notebook when migrating the existing Terraform state.
removed {
  from = databricks_notebook.setup_check
  lifecycle {
    destroy = false
  }
}

locals {
  runner_directory = "/Shared/electricity-demand-terraform"
  python           = abspath("${path.module}/../.venv/bin/python")
  job_name         = "electricity-demand-tree-check"
  timeout_seconds  = 900
  environment      = "5"
  dependencies = [
    "catboost==1.2.10",
    "databricks-sdk==0.170.0",
    "holidays==0.107",
    "lightgbm==4.7.0",
    "matplotlib==3.11.2",
    "mlflow==3.18.0",
    "numpy==2.5.4",
    "optuna==5.1.0",
    # Serverless environment 5's Databricks Connect requires pandas < 3, pyarrow < 25.
    "pandas==2.2.3",
    "pyarrow==24.0.0",
    "scikit-learn==1.9.1",
    "statsmodels==0.15.0",
    "xgboost==3.4.1",
  ]

  # Configure the existing script without editing or uploading into the Git folder.
  launcher = <<-PYTHON
    import json
    import os
    import runpy
    import sys
    import tempfile
    from pathlib import Path

    os.environ.update({
        "MLFLOW_TRACKING_URI": "databricks",
        "MLFLOW_REGISTRY_URI": "databricks-uc",
        "MLFLOW_UC_PREFIX": ${jsonencode(var.mlflow_uc_prefix)},
        "MLFLOW_EXPERIMENT_NAME": "/Shared/electricity-demand-terraform-check",
        "MLFLOW_DISABLE_TELEMETRY": "true",
    })
    repo = Path(${jsonencode(trimsuffix(var.databricks_project_path, "/"))})
    output_dir = Path(tempfile.mkdtemp(prefix="electricity-demand-")) / "val_2023"
    script = repo / "scripts" / "run_trees.py"
    if not script.is_file():
        raise FileNotFoundError(f"Training script not found: {script}")
    os.chdir(repo)
    sys.argv = [str(script), *sys.argv[1:], "--output-dir", str(output_dir)]
    runpy.run_path(str(script), run_name="__main__")

    import mlflow
    for summary in output_dir.glob("trees_*.json"):
        for record in json.loads(summary.read_text())["models"]:
            with mlflow.start_run(run_id=record["run_id"]):
                mlflow.log_artifact(str(summary), artifact_path="summaries")
                mlflow.log_artifact(
                    str(output_dir.parent / "validation_leaderboard.md"),
                    artifact_path="summaries",
                )
  PYTHON
}

resource "databricks_directory" "runner" {
  path = local.runner_directory
}

resource "databricks_workspace_file" "runner" {
  path           = "${databricks_directory.runner.path}/run_training.py"
  content_base64 = base64encode(local.launcher)
}

# Keep the old resource address so an existing setup job is updated in place.
resource "databricks_job" "setup_check" {
  name                = local.job_name
  max_concurrent_runs = 1
  timeout_seconds     = local.timeout_seconds

  environment {
    environment_key = "training"
    spec {
      environment_version = local.environment
      dependencies        = local.dependencies
    }
  }

  task {
    task_key        = "train_trees"
    environment_key = "training"
    max_retries     = 0
    timeout_seconds = local.timeout_seconds

    # Omitting cluster settings selects serverless compute.
    spark_python_task {
      python_file = databricks_workspace_file.runner.workspace_path
      source      = "WORKSPACE"
      parameters  = var.training_parameters
    }
  }
}

# Runs after initial creation or a configuration/revision change, not on every apply.
resource "terraform_data" "run_training" {
  triggers_replace = [
    databricks_job.setup_check.id,
    databricks_workspace_file.runner.path,
    sha256(jsonencode([local.job_name, local.timeout_seconds, local.environment])),
    sha256(local.launcher),
    sha256(jsonencode(local.dependencies)),
    sha256(jsonencode(var.training_parameters)),
    var.run_revision,
  ]

  provisioner "local-exec" {
    interpreter = [local.python, "-c"]
    environment = {
      DATABRICKS_HOST      = trimsuffix(var.databricks_host, "/")
      DATABRICKS_AUTH_TYPE = var.databricks_auth_type
      TRAINING_JOB_ID      = databricks_job.setup_check.id
      TRAINING_RUN_TOKEN   = "terraform-${self.id}"
    }
    command = <<-PYTHON
      import os
      from datetime import timedelta
      from databricks.sdk import WorkspaceClient

      workspace = WorkspaceClient()
      run = workspace.jobs.run_now(
          job_id=int(os.environ["TRAINING_JOB_ID"]),
          idempotency_token=os.environ["TRAINING_RUN_TOKEN"],
      )
      print(f"Run URL: {workspace.config.host}/#job/{os.environ['TRAINING_JOB_ID']}/run/{run.run_id}", flush=True)
      result = run.result(timeout=timedelta(minutes=20))
      state = result.state
      status = state.result_state.value if state and state.result_state else "UNKNOWN"
      if status != "SUCCESS":
          raise SystemExit(f"Databricks run ended with {status}. See the run URL above.")
      print("Databricks training completed successfully.", flush=True)
    PYTHON
  }
}
