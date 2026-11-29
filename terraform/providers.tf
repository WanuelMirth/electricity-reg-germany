terraform {
  required_version = ">= 1.7, < 2.0"

  required_providers {
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.114.2"
    }
  }
}

provider "databricks" {
  host      = var.databricks_host
  auth_type = var.databricks_auth_type
}
