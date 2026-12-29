"""Safe wrapper around google-cloud-bigquery with lazy imports for dual local/GCP mode."""

import os
from typing import Any


class BigQueryConfigError(RuntimeError):
    """Raised when GCP BigQuery configuration or credentials are missing."""


class BigQueryTool:
    """Lazy-loading BigQuery client wrapper.

    Importing this module in local mode will never fail even if
    `google-cloud-bigquery` or GCP credentials are not configured.
    """

    def __init__(self, project_id: str | None = None) -> None:
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "").strip()
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily initialize and return the BigQuery Client."""
        if not self.project_id:
            raise BigQueryConfigError(
                "GCP_PROJECT_ID is not set. Set GCP_PROJECT_ID in your .env file "
                "or switch EXECUTION_MODE=local."
            )

        if self._client is None:
            try:
                from google.cloud import bigquery
                from google.auth.exceptions import DefaultCredentialsError
            except ImportError as exc:
                raise BigQueryConfigError(
                    "google-cloud-bigquery is not installed. Run: pip install google-cloud-bigquery"
                ) from exc

            try:
                self._client = bigquery.Client(project=self.project_id)
            except DefaultCredentialsError as exc:
                raise BigQueryConfigError(
                    "Google Cloud credentials not found. Run 'gcloud auth application-default login' "
                    "or set GOOGLE_APPLICATION_CREDENTIALS."
                ) from exc

        return self._client

    def run_query(self, sql: str) -> list[dict[str, Any]]:
        """Execute a BigQuery SQL query and return rows as a list of dicts."""
        client = self._get_client()
        query_job = client.query(sql)
        results = query_job.result()
        return [dict(row.items()) for row in results]

    def create_bqml_logistic_model(
        self,
        table_ref: str,
        model_ref: str,
        target_col: str = "churn",
    ) -> list[dict[str, Any]]:
        """Create or replace a BigQuery ML logistic regression model."""
        sql = f"""
        CREATE OR REPLACE MODEL `{model_ref}`
        OPTIONS(
            model_type='LOGISTIC_REG',
            input_label_cols=['{target_col}']
        ) AS
        SELECT *
        FROM `{table_ref}`
        WHERE {target_col} IS NOT NULL
        """
        return self.run_query(sql)

    def evaluate_bqml_model(self, model_ref: str) -> list[dict[str, Any]]:
        """Evaluate a trained BigQuery ML model using ML.EVALUATE."""
        sql = f"SELECT * FROM ML.EVALUATE(MODEL `{model_ref}`)"
        return self.run_query(sql)
