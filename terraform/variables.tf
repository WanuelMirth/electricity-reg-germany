variable "databricks_host" {
  description = "Existing Azure Databricks workspace URL."
  type        = string

  validation {
    condition     = can(regex("^https://[^/]+/?$", var.databricks_host))
    error_message = "Use the workspace's HTTPS URL without a path."
  }
}

variable "databricks_auth_type" {
  description = "Use your az login session; alternatively use pat with DATABRICKS_TOKEN in the shell."
  type        = string
  default     = "azure-cli"

  validation {
    condition     = contains(["azure-cli", "pat"], var.databricks_auth_type)
    error_message = "Choose azure-cli or pat. Never put a token in tfvars."
  }
}

variable "databricks_project_path" {
  description = "Existing Git folder kept current by GitHub Actions."
  type        = string
  default     = "/Workspace/Shared/electricity-reg-germany"

  validation {
    condition     = startswith(var.databricks_project_path, "/Workspace/")
    error_message = "Use the full /Workspace/... Git folder path."
  }
}

variable "mlflow_uc_prefix" {
  description = "Existing Unity Catalog catalog.schema. prefix, including the trailing dot."
  type        = string

  validation {
    condition     = can(regex("^[A-Za-z_][A-Za-z0-9_]*\\.[A-Za-z_][A-Za-z0-9_]*\\.$", var.mlflow_uc_prefix))
    error_message = "Use catalog.schema. with a trailing dot."
  }
}

variable "training_parameters" {
  description = "Arguments passed to run_trees.py. The default is one untuned daily LightGBM run."
  type        = list(string)
  default     = ["--models", "lightgbm", "--task", "daily", "--no-tune", "--no-auto-promote"]

  validation {
    condition     = !contains(var.training_parameters, "--output-dir")
    error_message = "The launcher manages output-dir so the shared Git folder stays clean."
  }
}

variable "run_revision" {
  description = "Increase this to start one new run without changing the job, for example 1 to 2."
  type        = string
  default     = "1"
}
