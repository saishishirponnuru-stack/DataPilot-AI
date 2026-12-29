"""Data Analyst Agent for exploratory data analysis."""

from typing import Any
import pandas as pd
from src.tools.schema_validator import AnalysisReport, PipelineContext


class DataAnalystAgent:
    """Performs EDA: target balance, correlations, and high-risk segment breakdowns."""

    name = "DataAnalystAgent"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.cleaned_df is None:
            raise ValueError("cleaned_df is missing. Run DataQualityAgent first.")

        df: pd.DataFrame = ctx.cleaned_df
        target = ctx.target_column
        insights: list[str] = []
        correlations: dict[str, float] = {}
        segment_breakdowns: dict[str, Any] = {}

        if target in df.columns:
            target_counts = df[target].value_counts(normalize=True).to_dict()
            balance_str = ", ".join(f"{k}: {v:.1%}" for k, v in target_counts.items())
            insights.append(f"Target '{target}' class balance: {balance_str}.")
            segment_breakdowns["target_balance"] = {
                str(k): round(float(v), 4) for k, v in target_counts.items()
            }

            numeric_df = df.select_dtypes(include=["number"])
            if target in numeric_df.columns and len(numeric_df.columns) > 1:
                corr_series = numeric_df.corr()[target].drop(labels=[target]).dropna()
                sorted_corr = corr_series.reindex(
                    corr_series.abs().sort_values(ascending=False).index
                )
                correlations = {str(k): round(float(v), 4) for k, v in sorted_corr.items()}
                top_corr = list(correlations.items())[:3]
                if top_corr:
                    top_str = ", ".join(f"{k} ({v:+.3f})" for k, v in top_corr)
                    insights.append(f"Top numeric correlations with '{target}': {top_str}.")

            if "contract_type" in df.columns and pd.api.types.is_numeric_dtype(df[target]):
                seg = df.groupby("contract_type")[target].mean().sort_values(ascending=False)
                segment_breakdowns["contract_type_target_rate"] = {
                    str(k): round(float(v), 4) for k, v in seg.items()
                }
                top_seg = seg.index[0]
                insights.append(
                    f"Highest risk contract segment: '{top_seg}' ({seg.iloc[0]:.1%} {target} rate)."
                )
        else:
            insights.append(f"Target column '{target}' not found; ran general dataset summary.")

        ctx.analysis_report = AnalysisReport(
            target_column=target,
            summary_insights=insights,
            correlations=correlations,
            segment_breakdowns=segment_breakdowns,
        )
        return ctx
