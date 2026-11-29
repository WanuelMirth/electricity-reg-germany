output "training_job_id" {
  value = databricks_job.setup_check.id
}

output "training_job_url" {
  value = databricks_job.setup_check.url
}
