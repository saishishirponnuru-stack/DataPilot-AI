"""Shared Pydantic schemas for DataPilot-AI multi-agent pipeline."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class OutlierSummary(BaseModel):
    """IQR-based outlier summary for a single numeric column."""

    column: str
    outlier_count: int
    lower_bound: float
    upper_bound: float
    sample_outliers: list[float] = Field(default_factory=list)


class QualityReport(BaseModel):
    """Output of the Data Quality Agent."""

    row_count: int
    column_count: int
    columns: list[str]
    missing_values: dict[str, int] = Field(default_factory=dict)
    duplicate_rows: int = 0
    constant_columns: list[str] = Field(default_factory=list)
    outliers: list[OutlierSummary] = Field(default_factory=list)
    column_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    issues_found: list[str] = Field(default_factory=list)
    quality_score: float = 100.0
    passed: bool = True


class AnalysisReport(BaseModel):
    """Output of the Data Analyst Agent."""

    target_column: str | None = None
    summary_insights: list[str] = Field(default_factory=list)
    correlations: dict[str, float] = Field(default_factory=dict)
    segment_breakdowns: dict[str, Any] = Field(default_factory=dict)


class MLReport(BaseModel):
    """Output of the ML Agent."""

    execution_mode: Literal["local", "gcp"]
    model_type: str
    target_column: str
    metrics: dict[str, float] = Field(default_factory=dict)
    model_comparison: dict[str, dict[str, float]] = Field(default_factory=dict)
    feature_importance: dict[str, float] = Field(default_factory=dict)
    revenue_at_risk: float = 0.0
    notes: str = ""


class ResearchReport(BaseModel):
    """Output of the Research Agent."""

    domain_context: str = ""
    hypotheses: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    """Output of the Report Agent."""

    executive_summary: str
    key_findings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    markdown_report: str = ""


class PipelineContext(BaseModel):
    """Shared state passed between all 5 agents in the DataPilot-AI pipeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_path: str | None = None
    bq_table_ref: str | None = None
    target_column: str = "churn"
    execution_mode: Literal["local", "gcp"] = "local"
    output_dir: str = "outputs"
    cleaned_df: Any = Field(default=None, exclude=True)
    quality_report: QualityReport | None = None
    analysis_report: AnalysisReport | None = None
    ml_report: MLReport | None = None
    research_report: ResearchReport | None = None
    final_report: FinalReport | None = None
    errors: list[str] = Field(default_factory=list)
