"""Data Quality Agent for profiling, scoring, and safe cleaning."""

import pandas as pd
from src.tools.local_data_tool import load_csv, profile_csv
from src.tools.schema_validator import PipelineContext, QualityReport


def compute_quality_score(report: QualityReport) -> float:
    """Compute a 0-100 data quality score from missingness, duplicates, constants, and outliers."""
    if report.row_count == 0 or report.column_count == 0:
        return 0.0

    total_cells = report.row_count * report.column_count
    total_missing = sum(report.missing_values.values())
    missing_pct = (total_missing / total_cells) * 100.0
    dup_pct = (report.duplicate_rows / report.row_count) * 100.0
    total_outliers = sum(o.outlier_count for o in report.outliers)
    outlier_pct = (total_outliers / total_cells) * 100.0

    score = 100.0
    score -= min(30.0, missing_pct * 3.0)
    score -= min(25.0, dup_pct * 2.5)
    score -= min(20.0, len(report.constant_columns) * 10.0)
    score -= min(25.0, outlier_pct * 2.5)
    return round(max(0.0, min(100.0, score)), 2)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply safe cleaning: deduplicate and impute missing values with median/mode."""
    cleaned = df.drop_duplicates().copy()
    for col in cleaned.columns:
        if cleaned[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_val)
        else:
            mode_series = cleaned[col].mode(dropna=True)
            fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)
    return cleaned


class DataQualityAgent:
    """Profiles raw data, computes a quality score, and passes a cleaned DataFrame forward."""

    name = "DataQualityAgent"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.dataset_path:
            raise ValueError("PipelineContext.dataset_path is required for DataQualityAgent.")

        raw_profile = profile_csv(ctx.dataset_path)
        report = QualityReport(**raw_profile)
        report.quality_score = compute_quality_score(report)
        ctx.quality_report = report

        df = load_csv(ctx.dataset_path)
        ctx.cleaned_df = clean_dataframe(df)
        return ctx
